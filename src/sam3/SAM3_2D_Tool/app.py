"""Portable folder-based SAM3 text segmentation. No project/dataset imports."""
from pathlib import Path
import argparse,colorsys,contextlib,hashlib,json,os,re,sys,time,traceback
BASE=Path(__file__).resolve().parent
def resolve(value):
    s=str(value).replace('\\','/')
    if os.name!='nt' and re.match(r'^[A-Za-z]:/',s):s='/mnt/'+s[0].lower()+s[2:]
    p=Path(s);return (p if p.is_absolute() else BASE/p).resolve()
def write(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)
def words(path):
    result=list(dict.fromkeys(x.strip() for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip() and not x.lstrip().startswith('#')))
    if not result:raise ValueError('prompts.txt is empty')
    return result
def discover(source,recursive):
    if not source.exists():raise ValueError('Input path does not exist: '+str(source))
    images=[source] if source.is_file() else [p for p in (source.rglob('*') if recursive else source.iterdir()) if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp'}]
    if not images:raise ValueError('No images. Put images into input/ or edit config.json input.')
    return sorted(images,key=lambda p:str(p).lower())
def dedup(candidates):
    import numpy as np
    kept=[]
    for c in sorted(candidates,key=lambda c:c['score']+.06*(1-c['fraction']),reverse=True):
        duplicate=False
        for k in kept:
            inter=int((c['mask']&k['mask']).sum());iou=inter/max(1,c['area']+k['area']-inter);contained=inter/max(1,min(c['area'],k['area']))
            if iou>=.82 or (contained>=.96 and iou>=.55):duplicate=True;break
        if not duplicate:kept.append(c)
    return kept
def compose(candidates,h,w,minimum):
    import numpy as np
    candidates=list(candidates)
    while True:
        if len(candidates)>=65536:raise ValueError('Too many instances for uint16 IDs')
        ids=np.zeros((h,w),np.uint16);quality=np.full((h,w),-1.,np.float32)
        for i,c in enumerate(candidates,1):
            value=c['score']+.10*(1-c['fraction']);take=c['mask']&(value>quality);ids[take]=i;quality[take]=value
        counts=np.bincount(ids.ravel(),minlength=len(candidates)+1)[1:]
        keep=[c for c,count in zip(candidates,counts) if count>=minimum]
        if len(keep)==len(candidates):return candidates,ids
        candidates=keep
def run(args):
    import numpy as np
    from PIL import Image,ImageOps
    cfg=json.loads(resolve(args.config).read_text(encoding='utf-8-sig'))
    allowed={'input','output','prompts','checkpoint','recursive','confidence','min_area_fraction','max_area_fraction','min_visible_pixels','min_visible_fraction','save_prompt_masks','save_prompt_overlays'}
    if set(cfg)-allowed:raise ValueError('Unknown settings: '+str(set(cfg)-allowed))
    prompts=words(resolve(cfg['prompts']));source=resolve(cfg['input']);files=discover(source,cfg.get('recursive',False));output=resolve(cfg['output']);checkpoint=resolve(cfg['checkpoint'])
    if source.is_dir() and (output==source or source in output.parents):raise ValueError('Output must be outside input directory')
    if not checkpoint.is_file():raise ValueError('Missing checkpoint: '+str(checkpoint))
    lo,hi=float(cfg['min_area_fraction']),float(cfg['max_area_fraction'])
    if not 0<=lo<=hi<=1 or not 0<float(cfg['confidence'])<=1:raise ValueError('Invalid confidence/area settings')
    if int(cfg['min_visible_pixels'])<1 or not 0<=float(cfg['min_visible_fraction'])<=1:raise ValueError('Invalid minimum visible area')
    if args.limit:
        if args.limit<1:raise ValueError('--limit must be positive')
        files=files[:args.limit]
    for p in files:
        with Image.open(p) as im:im.verify()
    info=dict(images=len(files),prompts=prompts,checkpoint=str(checkpoint),input=str(source),output=str(output))
    print(json.dumps(info,ensure_ascii=False,indent=2),flush=True)
    if args.check:return
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA GPU unavailable. Check NVIDIA driver, WSL GPU and CUDA PyTorch installation.')
    sys.path.insert(0,str(BASE/'vendor'))
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    inventory=[dict(path=str(p),bytes=p.stat().st_size,mtime=p.stat().st_mtime_ns) for p in files]
    digest=hashlib.sha256(json.dumps(dict(config=cfg,prompts=prompts,images=inventory),sort_keys=True).encode()).hexdigest()
    if args.resume:
        folder=resolve(args.resume)
        if not folder.is_dir() or json.loads((folder/'run.json').read_text(encoding='utf-8'))['fingerprint']!=digest:raise ValueError('Resume inputs or prompts changed. Start a new run.')
    else:
        folder=output/(time.strftime('run_%Y%m%d_%H%M%S')+'_'+str(os.getpid()));folder.mkdir(parents=True,exist_ok=False)
        write(folder/'run.json',dict(fingerprint=digest,config=cfg,prompts=prompts,images=inventory,local_ids_only=True))
    print('RESULTS: '+str(folder),flush=True)
    for sub in ['ids','colored','overlay','metadata','prompt_masks','prompt_overlays']:(folder/sub).mkdir(exist_ok=True)
    import fcntl
    with (folder/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        try:
            with torch.inference_mode(),torch.autocast('cuda',dtype=dtype):
                model=build_sam3_image_model(checkpoint_path=str(checkpoint),load_from_HF=False,device='cuda')
                processor=Sam3Processor(model,device='cuda',confidence_threshold=float(cfg['confidence']))
                for index,p in enumerate(files,1):
                    rel=p.name if source.is_file() else str(p.relative_to(source));name=re.sub(r'[^A-Za-z0-9_-]','_',p.stem)[:60]+'_'+hashlib.sha256(rel.encode()).hexdigest()[:10]
                    meta=folder/'metadata'/f'{name}.json'
                    if meta.exists() and all((folder/sub/f'{name}.{ext}').exists() for sub,ext in [('ids','png'),('colored','png'),('overlay','jpg')]):continue
                    image=ImageOps.exif_transpose(Image.open(p)).convert('RGB');rgb=np.array(image);w,h=image.size;state=processor.set_image(image);candidates=[];audit=[]
                    for pi,prompt in enumerate(prompts,1):
                        result=processor.set_text_prompt(prompt=prompt,state=state);union=np.zeros((h,w),bool);scores=[]
                        for mask,score in zip(result['masks'].cpu().numpy()[:,0],result['scores'].float().cpu().numpy()):
                            mask=mask.astype(bool);area=int(mask.sum());union|=mask;scores.append(float(score))
                            if lo<=area/(h*w)<=hi:candidates.append(dict(mask=mask,score=float(score),label=prompt,area=area,fraction=area/(h*w)))
                        audit.append(dict(prompt=prompt,prompt_index=pi,scores=scores,pixels=int(union.sum())))
                        if cfg['save_prompt_masks']:Image.fromarray((union*255).astype(np.uint8)).save(folder/'prompt_masks'/f'{name}__p{pi:03d}.png')
                        if cfg['save_prompt_overlays']:
                            overlay=rgb.copy();overlay[union]=(overlay[union]*.4+np.array([255,30,30])*.6).astype(np.uint8);Image.fromarray(overlay).save(folder/'prompt_overlays'/f'{name}__p{pi:03d}.jpg',quality=93)
                    kept,ids=compose(dedup(candidates),h,w,max(int(cfg['min_visible_pixels']),int(h*w*cfg['min_visible_fraction'])))
                    palette=np.zeros((len(kept)+1,3),np.uint8)
                    instances=[]
                    for i,c in enumerate(kept,1):
                        palette[i]=np.array(colorsys.hsv_to_rgb(i*.61803398875%1,.7,.96))*255;ys,xs=np.where(ids==i)
                        instances.append(dict(id=i,label=c['label'],score=c['score'],area=len(xs),box=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]))
                    Image.fromarray(ids).save(folder/'ids'/f'{name}.png');Image.fromarray(palette[ids]).save(folder/'colored'/f'{name}.png')
                    overlay=rgb.copy();valid=ids>0;overlay[valid]=(overlay[valid]*.52+palette[ids[valid]]*.48).astype(np.uint8);Image.fromarray(overlay).save(folder/'overlay'/f'{name}.jpg',quality=94)
                    assert np.array_equal(np.array(Image.open(folder/'ids'/f'{name}.png')),ids)
                    write(meta,dict(source=rel,output_name=name,image_size=[w,h],coverage=float(valid.mean()),instances=instances,prompt_results=audit))
                    write(folder/'progress.json',dict(status='running',completed=index,total=len(files),last_image=rel));print(f'DONE {index}/{len(files)} {rel}: {len(instances)} instances',flush=True)
                    del state,candidates,result;torch.cuda.empty_cache()
            write(folder/'progress.json',dict(status='complete',completed=len(files),total=len(files)))
        except Exception:
            write(folder/'progress.json',dict(status='failed',error=traceback.format_exc()));raise
if __name__=='__main__':
    parser=argparse.ArgumentParser(description='SAM3 folder segmentation; edit prompts.txt to add concepts')
    parser.add_argument('--config',default='config.json');parser.add_argument('--check',action='store_true');parser.add_argument('--resume');parser.add_argument('--limit',type=int)
    run(parser.parse_args())

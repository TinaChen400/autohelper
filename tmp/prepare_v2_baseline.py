import subprocess,pathlib,zipfile,hashlib,json,datetime
r=pathlib.Path(__file__).resolve().parents[1]
b=r/'backups'/('v2_baseline_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'));b.mkdir(parents=True)
def git(*args):return subprocess.check_output(['git',*args],cwd=r)
names=sorted(set(n for n in git('ls-files','-z','--cached','--others','--exclude-standard').decode('utf-8').split('\0') if n))
meta={'branch':git('branch','--show-current').decode().strip(),'head':git('rev-parse','HEAD').decode().strip(),'status':git('status','--porcelain=v1').decode('utf-8'),'files':{}}
(b/'unstaged.patch').write_bytes(git('diff','--binary'));(b/'staged.patch').write_bytes(git('diff','--cached','--binary'))
with zipfile.ZipFile(b/'workspace_source.zip','w',zipfile.ZIP_DEFLATED) as z:
 for n in names:
  p=r/n
  if p.is_file():
   data=p.read_bytes();z.writestr(n.replace('\\','/'),data);meta['files'][n]={'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
with zipfile.ZipFile(b/'workspace_source.zip') as z:
 assert z.testzip() is None
 for n,v in meta['files'].items():assert hashlib.sha256(z.read(n.replace('\\','/'))).hexdigest()==v['sha256']
meta['archive_sha256']=hashlib.sha256((b/'workspace_source.zip').read_bytes()).hexdigest()
(b/'manifest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
(r/'tmp/v2_baseline_location.txt').write_text(str(b),encoding='utf-8')
print(json.dumps({'backup':str(b),'files':len(meta['files']),'archive_sha256':meta['archive_sha256']},ensure_ascii=False))

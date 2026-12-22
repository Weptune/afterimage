import {readFileSync,writeFileSync} from 'node:fs'
const dir=new URL('../../../docs/evidence/afterimage-general/',import.meta.url)
const read=name=>JSON.parse(readFileSync(new URL(name+'.json',dir),'utf8'))
const data={panels:read('manifest'),coverage:read('coverage'),checks:read('sensitivity').counts}
const html=readFileSync(new URL('view.html',import.meta.url),'utf8')
writeFileSync(new URL('coverage.html',dir),html.replace('/*DATA*/{}',()=>JSON.stringify(data).replaceAll('<','\\u003c')))

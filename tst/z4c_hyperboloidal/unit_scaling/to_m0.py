"""Convert a legacy-unit (M0=1/3) hyperboloidal deck to M0=1. usage: to_m0.py in out"""
import re,sys
s=open(sys.argv[1]).read()
rules=[(r'(?:tlim|dt|start_time_\d+|stop_time_\d+)',3.0),(r'co_\d+_mass',3.0),(r'mass_tol_\d+',3.0),(r'hmean_tol_\d+',3.0),
       (r'expansion_rms_tol_\d+',1/3.0),(r'flow_alpha_beta_const_\d+',9.0)]
out=[]
for line in s.split('\n'):
    for pat,f in rules:
        m=re.match(r'^(?P<k>%s)(?P<e>\s*=\s*)(?P<v>\S+)(?P<r>.*)$'%pat,line)
        if m: line=m['k']+m['e']+repr(float(m['v'])*f)+m['r']; break
    out.append(line.replace('M0=1/3','M0=1'))
text='\n'.join(out)
if 'reference_mass' not in text:
    text=re.sub(r'^(<z4c_hyperboloidal>[^\n]*\n)',r'\1reference_mass = 1\n',text,count=1,flags=re.M)
open(sys.argv[2],'w').write('# units: M0 = 1 (times in M0)\n'+text)

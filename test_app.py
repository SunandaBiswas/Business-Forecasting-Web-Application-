import time
from streamlit.testing.v1 import AppTest
t0=time.time()
at=AppTest.from_file('app.py',default_timeout=180).run()
print('MAIN exc',[e.value for e in at.exception]); print('title',at.title[0].value)
print([(m.label,m.value,m.delta) for m in at.metric][:4])
print('insights:',len([i for i in at.info if 'Business insight' in i.value]))
for i in at.info[:4]: print(' -',i.value[:230])
for name in ['MARINE','FIRE','AVIATION','MOTOR','MISC','ENGINEERING']:
    at.sidebar.selectbox[0].select(name).run()
    print(name,'exc',[e.value for e in at.exception],[m.value for m in at.metric][:3])
at=AppTest.from_file('pages/1_Ask_the_Forecast.py',default_timeout=120).run()
print('CHAT exc',[e.value for e in at.exception])
at.chat_input[0].set_value('What is the Nov-Dec 2026 forecast for Marine?').run()
print('CHAT exc',[e.value for e in at.exception]); print([w.value[:120] for w in at.warning])
for m in at.chat_message: print(m.name, str(m.markdown[0].value)[:400] if m.markdown else '')
print('secs',round(time.time()-t0,1))

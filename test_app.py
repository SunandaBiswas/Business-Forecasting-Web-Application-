"""Headless smoke test of every page:  python test_app.py"""
import time

from streamlit.testing.v1 import AppTest

PAGES = ["all_business.py", "pages/1_Premium_vs_Claims.py", "pages/2_Client_Outlook.py", "pages/3_Claims_Forecast_Models.py",
         "pages/4_Growth_Rate_vs_Forecast_Models.py", "pages/5_Excel_Report_Builder.py", "pages/6_Ask_the_Forecast.py"]
LINES = ["ALL BUSINESS", "MARINE", "FIRE", "MISC", "MOTOR", "ENGINEERING", "AVIATION"]
t0 = time.time()
fails = 0
for p in PAGES:
    at = AppTest.from_file(p, default_timeout=240).run()
    exc = [e.value for e in at.exception]
    print(f"{p:36s} exceptions={exc[:1]} metrics={[m.value for m in at.metric][:3]}")
    fails += bool(exc)
    if p.startswith("pages/") and p[6] in "1234":
        for d in LINES:
            at.sidebar.selectbox(key="dept_widget").select(d).run()
            exc = [e.value for e in at.exception]
            fails += bool(exc)
            print(f"   {d:13s} exceptions={exc[:1]} insights={sum('Business insight' in i.value for i in at.info)} "
                  f"warnings={len(at.warning)}")
    if p.endswith("Report_Builder.py"):
        at.multiselect[0].set_value(["MARINE", "FIRE"]).run()
        at.button[0].click().run()
        exc = [e.value for e in at.exception]
        fails += bool(exc)
        print("   build report: exceptions", exc[:1], "| download buttons:", len(at.get("download_button")), "|", [s.value for s in at.success])
    if p.endswith("Ask_the_Forecast.py"):
        at.chat_input[0].set_value("Which clients are expected to claim most in Marine?").run()
        print("   chat:", [e.value for e in at.exception][:1], str(at.chat_message[-1].markdown[0].value)[:160].replace("\n", " "))
print("FAILED" if fails else "ALL PAGES OK", f"in {time.time() - t0:.0f}s")

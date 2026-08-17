import os
import sys
import webbrowser
import threading
import time

def open_browser():
    time.sleep(1.2)
    url = "http://localhost:5000"
    print(f"\n🚀 Opening Can I borrow.ai Frontend at: {url}")
    webbrowser.open(url)

if __name__ == "__main__":
    from app import app
    
    threading.Thread(target=open_browser, daemon=True).start()
    
    print("\n" + "="*60)
    print("  Can I borrow.ai — Loan Default Risk Engine")
    print("  Models: Logistic Regression (Active) & LightGBM")
    print("  Server running on http://localhost:5000")
    print("="*60 + "\n")
    
    app.run(host="0.0.0.0", port=5000, debug=False)

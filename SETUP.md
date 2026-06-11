# 🚀 Setup Guide - AI Image Detector

## What You Need to Install

### 1. Node.js (MISSING - You need this!)

**Why:** The frontend (React app) needs Node.js to run.

**How to install:**
1. Go to: https://nodejs.org/
2. Click the **green LTS button** (Recommended For Most Users)
3. Download and run the installer
4. Click **Next** through all steps (keep defaults)
5. **Restart VS Code** after installation
6. Verify by opening a new terminal and typing:
   ```bash
   node --version
   npm --version
   ```

---

### 2. Python Packages (Backend)

**Why:** The AI models and API server need these Python libraries.

**How to install:**

Open VS Code terminal (`Ctrl + ~`) and run these commands ONE BY ONE:

```bash
cd c:/Users/kesam/OneDrive/Desktop/AI/backend
```

```bash
python -m venv venv
```

```bash
venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

> ⏳ This will take 5-10 minutes. It downloads PyTorch, YOLOv8, and other AI libraries.

---

### 3. Node.js Packages (Frontend)

**Why:** React, Vite, and other frontend tools need these.

**How to install:**

Open a **NEW terminal** (click the `+` button in the terminal panel) and run:

```bash
cd c:/Users/kesam/OneDrive/Desktop/AI/frontend
```

```bash
npm install
```

> ⏳ This will take 2-3 minutes.

---

## ✅ Checklist

| Step | What | Status | Command/Action |
|------|------|--------|----------------|
| 1 | Install Node.js | ❌ NOT DONE | Download from nodejs.org |
| 2 | Create Python venv | ⬜ PENDING | `python -m venv venv` |
| 3 | Activate venv | ⬜ PENDING | `venv\Scripts\activate` |
| 4 | Install Python packages | ⬜ PENDING | `pip install -r requirements.txt` |
| 5 | Install Node packages | ⬜ PENDING | `npm install` |
| 6 | Run Backend | ⬜ PENDING | `uvicorn main:app --reload` |
| 7 | Run Frontend | ⬜ PENDING | `npm run dev` |

---

## 🖥️ VS Code Extensions (Optional but Recommended)

Press `Ctrl+Shift+X` to open Extensions, then search and install:

1. **ES7+ React/Redux/React-Native snippets** - React code helpers
2. **Python** (by Microsoft) - Python language support
3. **Pylance** (by Microsoft) - Better Python IntelliSense
4. **Prettier - Code: formatter** - Auto-format your code

---

## 🏃 How to Run After Installation

You need **TWO terminals** running at the same time:

### Terminal 1 - Backend Server:
```bash
cd c:/Users/kesam/OneDrive/Desktop/AI/backend
venv\Scripts\activate
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### Terminal 2 - Frontend App:
```bash
cd c:/Users/kesam/OneDrive/Desktop/AI/frontend
npm run dev
```

Then open your browser to: **http://localhost:5173**

---

## ❓ Troubleshooting

**"'node' is not recognized"**
→ You haven't installed Node.js yet. Go to https://nodejs.org and download it.

**"pip is not recognized"**
→ Python might not be in your PATH. Try `py -m pip` instead of `pip`.

**Installation takes too long**
→ This is normal for PyTorch. It's a large library. Just wait.

**"Port 8000 is already in use"**
→ Something else is using port 8000. Use a different port:
```bash
uvicorn main:app --reload --port 8001
```

---

## 💬 Need Help?

If you get stuck on any step, tell me the exact error message and I'll help you fix it!


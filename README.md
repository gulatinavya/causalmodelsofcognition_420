
# Causal Models for Cognition

**PSYCH 420 – Computational Neuroscience**

A group presentation exploring how the brain identifies causes from sensory information, with a focus on causal inference and Bayesian models of cognition.

---

## Getting Started

Follow these instructions to download and run the presentation on your computer.

### 1. Install the required software

Before starting, make sure you have:

- [Node.js](https://nodejs.org/) (choose the LTS version)
- [Git](https://git-scm.com/downloads)
- [Visual Studio Code](https://code.visualstudio.com/) (recommended)

### 2. Clone the repository

Open your Terminal (Mac) or Command Prompt (Windows).

Copy and paste:

```bash
git clone https://github.com/gulatinavya/causalmodelsofcognition_420.git
```

Move into the project folder:

```bash
cd causalmodelsofcognition_420
```

### 3. Open the project in VS Code

Run:

```bash
code .
```

Alternatively, open VS Code manually:

1. Open Visual Studio Code.
2. Select **File → Open Folder**.
3. Select the `causalmodelsofcognition_420` folder.

### 4. Install project dependencies

In VS Code:

1. Select **Terminal → New Terminal**.
2. Run:

```bash
npm install
```

Wait until installation finishes.

### 5. Start the presentation

In the same terminal, run:

```bash
npm run dev
```

You should see a local address similar to:

```text
http://localhost:5173/
```

Open that address in your browser.

Your presentation should now be running!

---

## Presentation Controls

| Key | Action |
|---|---|
| → | Next slide |
| ← | Previous slide |
| F | Full screen |
| Esc | Exit full screen |

---

## Making Changes

You can edit the presentation using Visual Studio Code.

- `index.html` – Presentation slides and content
- `src/main.js` – Reveal.js presentation settings
- `src/style.css` – Colours, fonts, and visual styling

Save your changes and the browser should update automatically.

---

## Uploading Your Changes to GitHub

After editing, open the VS Code terminal and run:

```bash
git add .
git commit -m "Update presentation"
git push
```

Your changes will then be uploaded to GitHub.

---

## Troubleshooting

**Problem: `npm: command not found`**

Install Node.js LTS and restart your terminal.

**Problem: `git: command not found`**

Install Git and restart your terminal.

**Problem: The presentation does not open**

Make sure you are inside the project folder and have run:

```bash
npm install
```

Then try:

```bash
npm run dev
```

**Problem: The browser cannot connect**

Check that the Vite development server is still running in your terminal. If it has stopped, run `npm run dev` again.

---

**Course:** PSYCH 420 – Computational Neuroscience  
**Project:** Causal Models for Cognition

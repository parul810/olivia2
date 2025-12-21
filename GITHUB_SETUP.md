# GitHub Setup Instructions for Olivia2

## Step 1: Create Repository on GitHub
1. Go to: https://github.com/new
2. Repository name: `Olivia2`
3. Owner: `parul810`
4. Description: `OLIVIA V2 - AI-powered radiology booking assistant with LLM-based intent classification`
5. Visibility: **Private** (recommended for healthcare applications)
6. **DO NOT** check "Add a README file", "Add .gitignore", or "Choose a license"
7. Click "Create repository"

## Step 2: Push Your Code

After creating the repository, run these commands in your terminal:

```bash
cd /Users/parul/CursorProjects/OliviaV2

# Add the GitHub remote
git remote add origin https://github.com/parul810/Olivia2.git

# Rename branch to main (optional, GitHub default)
git branch -M main

# Push your code
git push -u origin main
```

## Step 3: Verify

Go to: https://github.com/parul810/Olivia2

You should see all your files including:
- agents.py
- main.py
- workflow_runtime.py
- All workflow JSON files
- README.md
- And more!

## Alternative: If you want to make it public

If you want the repository to be public (open source), you can change the visibility later in:
Repository Settings → Danger Zone → Change repository visibility

---

**Note**: Make sure your `.env` file is NOT pushed (it's already in .gitignore) as it contains your OpenAI API key!

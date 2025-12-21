#!/bin/bash

# Script to push OLIVIA V2 to GitHub
# Run this AFTER creating the repository on GitHub

echo "================================================"
echo "  OLIVIA V2 - GitHub Push Script"
echo "================================================"
echo ""
echo "Make sure you've created the repository at:"
echo "https://github.com/parul810/Olivia2"
echo ""
read -p "Have you created the repository? (y/n): " -n 1 -r
echo ""

if [[ ! $REPLY =~ ^[Yy]$ ]]
then
    echo "Please create the repository first at: https://github.com/new"
    echo "Repository name: Olivia2"
    echo "Owner: parul810"
    exit 1
fi

echo ""
echo "Setting up remote and pushing..."
echo ""

# Add remote
git remote add origin https://github.com/parul810/Olivia2.git

# Rename branch to main
git branch -M main

# Push to GitHub
git push -u origin main

echo ""
echo "================================================"
echo "  ✅ Successfully pushed to GitHub!"
echo "================================================"
echo ""
echo "View your repository at:"
echo "https://github.com/parul810/Olivia2"
echo ""

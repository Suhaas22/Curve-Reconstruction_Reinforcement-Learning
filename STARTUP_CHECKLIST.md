# ⚡ STARTUP CHECKLIST

## ✅ Quick Verification (2 minutes)

- [ ] All 13 files are present in your project directory
- [ ] You have Python 3.7 or higher installed
- [ ] You have pip package manager available

---

## ✅ Installation (1 minute)

```bash
# Run this command once
pip install -r requirements.txt
```

After running, you should see:
- ✅ numpy installed
- ✅ opencv-python installed
- ✅ panda3d installed
- ✅ gymnasium installed
- ✅ matplotlib installed

---

## ✅ Validation (1 minute)

```bash
# Run the validation script
python validate.py
```

Expected output:
```
✓ All tests completed successfully!

Your implementation is ready to use:
  1. Run: python train.py
  2. Evaluate with: python evaluate.py ppo_agent.npz
  3. Visualize with: python Beadsimulation.py ppo_agent.npz
```

---

## ✅ Training (5-30 minutes depending on epochs)

```bash
# Start training
python train.py
```

Expected output:
```
Initializing PPO + GAE agent...
Creating environment...
Starting training...
Epoch 10/50 | Reward: ... | Coverage: ... | Best Reward: ...
...
Training completed!
Best Reward: XX.XX
Best Coverage: XX.XX%
```

After training completes, you'll have:
- ✅ `ppo_agent.npz` - Your trained model
- ✅ `training_metrics.png` - Training plot
- ✅ `checkpoints/` - Checkpoint files

---

## ✅ Evaluation (1 minute)

```bash
# Evaluate the trained model
python evaluate.py ppo_agent.npz
```

Expected output:
```
Episode 1/5 | Reward: ... | Coverage: ... | Success: True
Episode 2/5 | Reward: ... | Coverage: ... | Success: True
...
Success Rate: 100.0% (5/5 episodes)
```

---

## ✅ Visualization (Run as long as you want)

```bash
# Visualize the agent in 3D
python Beadsimulation.py ppo_agent.npz
```

Controls:
- **SPACE** - Pause/Resume
- **R** - Reset episode
- **Q** - Quit

---

## ⚠️ Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'numpy'"
**Solution:** Run `pip install -r requirements.txt`

### Issue: Validation fails with errors
**Solution:** Check Python version (3.7+), reinstall dependencies

### Issue: Training is very slow
**Solution:** Reduce `num_epochs` in train.py, use simpler image

### Issue: Panda3D won't display
**Solution:** Update graphics drivers, or use evaluation.py instead

**For more help:** See QUICKSTART.md → Troubleshooting

---

## 📚 Where to Go Next

1. **Want to understand?** → Read INDEX.md
2. **Want to get started?** → Read QUICKSTART.md
3. **Want full details?** → Read README.md
4. **Want to debug?** → Run validate.py
5. **Want to experiment?** → Edit train.py parameters

---

## 🎯 Success Checklist

After completing the startup:

- [ ] `pip install -r requirements.txt` - Dependencies installed
- [ ] `python validate.py` - All tests pass
- [ ] `python train.py` - Model trained successfully
- [ ] `ppo_agent.npz` - Model file created
- [ ] `python evaluate.py ppo_agent.npz` - Evaluation succeeds
- [ ] `python Beadsimulation.py ppo_agent.npz` - Visualization works

**If all checked, YOU ARE DONE! 🎉**

---

## 📞 Emergency Guide

| Problem | Action | Help |
|---------|--------|------|
| Won't run | Run `python validate.py` | Check output for errors |
| Import error | Run `pip install -r requirements.txt` | Reinstall dependencies |
| Training fails | Run `python validate.py` | Check component tests |
| Low performance | Read QUICKSTART.md | Troubleshooting section |
| Visualization issues | Use `evaluate.py` instead | Check graphics drivers |

---

## ✨ You're All Set!

Your PPO + GAE image tracing agent is ready to go.

**Start here:**
```bash
python validate.py
```

**Questions?** Check INDEX.md for navigation.

---

*Last Update: 2026-04-30*  
*Status: ✅ Ready*


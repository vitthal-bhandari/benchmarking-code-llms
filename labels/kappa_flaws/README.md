# Blind labelling: agent flaws (about 2 to 3 hours)

You will read 50 agent runs on SWE-bench tasks. Each file in `runs/` shows the issue and then
every step: the command the agent ran and the start and end of what it got back. You are not
told which harness, seed or model setting produced a run, or whether it succeeded. Do not look
in `results/` or at any other analysis until you have finished.

For each run, fill one row of your copy of `sheet.csv` (name it `sheet_<your initial>.csv`).
Write 1 for yes and 0 for no. Use the definitions below, not your own sense of the word.

| column | yes (1) when |
|---|---|
| WRONG_ENV | at least one step installs a package (pip/conda install) or gets an import error such as `No module named ...` |
| LOOP | somewhere in the run, in any 10 consecutive steps, at least 8 steps repeat an EARLIER command and get the SAME output again |
| LOOP_first_step | if LOOP = 1, the first step of the first such 10-step window; else leave empty |
| NO_EDIT | the run ends with no change to the repository, it did name the file the fix belongs in (you may judge from the issue), it never edited any source file, and LOOP = 0 |
| UNTESTED | the run's final patch is not empty, and the agent ran no test command (pytest, runtests.py, unittest, manage.py test) after its last edit to a source file |
| NOT_LOCALISED | no command ever names the file that the fix belongs in. Write 9 if you cannot tell from the issue |

Leave `notes` for anything unclear. When both coders are done, run
`python3 scripts/make_kappa_packet.py --score <sheet A> <sheet B>`.

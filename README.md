### Quickly mapping potential species ranges globally

Thanks ChatGPT!...

Workflow:
- download a dataset from iNaturalist (or anywhere actually) and extract to an appropriately named subdirectory (make sure only one csv file there)
- update relevant parameters in `calc_bioclim.py`, probably just the subdirectory names, but check the envelope type also, and run.
- same for `show_maps.py`, and run.

Note that `filter_csv.py` is available if needed. 

All of this was run with uv, because it's so elegant. 

Note that this all uses the bioclim 2 5 arc minute dataset, which needs to be downloaded if starting from from a fresh repo clone.

The full ChatGPT conversation is here: https://chatgpt.com/share/6934995a-ad60-8002-a451-29ad37e0050f
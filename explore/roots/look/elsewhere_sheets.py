"""beam: every candidate of elsewhere.json on another human box, and 20 random ones with none of the three places on the object."""
from sheet import *

L = [x for x in cache.load_json(Path(__file__).parent / "elsewhere.json")["items"] if x["src"] == "beam"]; _, D, _ = table()
a = [x for x in L if x["kind"].startswith("other")]; b = [x for x in L if x["kind"] == "nothing" and not x["any3"]]; b = [b[k] for k in np.random.default_rng(1).permutation(len(b))[:20]]
def item(x):
    h = D["beam", x["id"]]["human"]; return dict(id=x["id"], title=f"[{x['word']}] on {x['other'] if x['kind'] != 'nothing' else 'nothing'} | {x['draft']}", look=[x["look"]], own=[q for o, _, q in h if o == x["o"]], other=[q for o, _, q in h if o == x["other"]] if x["kind"] != "nothing" else [])
sheets("other", [item(x) for x in a]); sheets("nothing", [item(x) for x in b]); cache.save_json(dict(other=a, nothing=b), TMP / "elsewhere_key.json")

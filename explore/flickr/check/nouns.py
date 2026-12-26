"""What do five people say about a thing? The nouns of Flickr8k captions as claims with four answers, not two (NOT.md). CPU.

answer(word, captions) -> (kind, share of the captions): "said"; "near": a word that leaves it open (person for man, field for grass); "rival": a word that takes its place (woman for man); "silent": nothing of the kind.
A concept is a line of THINGS: name = its words; "~" words that leave it open. The concepts of one group are rivals of each other, except the pairs in TOGETHER.
"""
import collections
import re
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / "explore/learned"), str(ROOT), str(ROOT / "scripts")]
PEOPLE = "person people adult couple someone player rider skateboarder snowboarder skier surfer climber hiker biker cyclist bicyclist motorcyclist runner jogger racer worker performer dancer swimmer friend family crowd group team child kid toddler teenager teen youth baby infant owner pedestrian tourist fan parent athlete wrestler skater kayaker rower"
THINGS = {
    "people": f"""man = man men guy gentleman male dude husband father dad businessman cowboy fisherman ~ {PEOPLE}
        woman = woman women lady female wife mother mom bride businesswoman ~ {PEOPLE} girl
        boy = boy ~ {PEOPLE} male guy brother
        girl = girl ~ {PEOPLE} female lady woman women sister""",
    "animal": """dog = dog puppy greyhound retriever terrier poodle shepherd collie labrador lab dalmatian bulldog husky dachshund chihuahua spaniel boxer rottweiler beagle pug doberman corgi hound ~ animal pet
        cat = cat kitten ~ animal pet
        horse = horse pony colt stallion bronco ~ animal bull rodeo
        cow = cow bull calf cattle ~ animal rodeo
        sheep = sheep lamb goat ~ animal
        bird = bird duck pigeon seagull gull goose geese eagle parrot swan flamingo crane pelican heron hawk owl ~ animal
        deer = deer elk antelope moose ~ animal""",
    "ground": """grass = grass lawn grassy ~ field yard backyard park meadow outdoors outside garden hill pasture playground soccer football baseball
        snow = snow snowy ~ winter ski skier snowboard snowboarder snowmobile sled slope ice
        beach = beach shore seashore shoreline coast sand sandy ~ ocean sea water wave surf desert
        street = street road sidewalk pavement highway roadway crosswalk intersection asphalt curb ~ city town traffic driveway concrete cement path parking lot
        dirt = dirt mud muddy dusty dust ~ trail path ground track road field
        floor = floor carpet rug ~ room indoors inside gym kitchen house""",
    "water": """pool = pool ~ water swim swimming
        ocean = ocean sea ~ water wave surf surfer beach shore
        lake = lake pond ~ water river shore dock
        river = river stream creek brook rapid whitewater ~ water lake waterfall kayak canoe raft
        fountain = fountain sprinkler ~ water splash hose""",
    "place": """field = field meadow pasture ~ grass lawn grassy yard park hill soccer football baseball
        woods = woods forest wooded ~ tree park trail outdoors branch
        mountain = mountain mountainside cliff peak ~ hill rock hike hiker climb climber slope snow snowy
        hill = hill hillside slope ~ mountain cliff ramp downhill
        building = building house skyscraper church castle ~ city street store shop restaurant wall town window urban door
        park = park playground ~ grass yard field bench skate swing slide outdoors skateboard tree""",
    "wheels": """bicycle = bicycle bike cycle cyclist bicyclist biker bmx tricycle ~ rider vehicle race racer ramp stunt motorcycle
        motorcycle = motorcycle motorbike dirtbike motorcyclist motocross moped ~ rider bike biker race racer vehicle
        skateboard = skateboard skateboarder skateboarding ~ skate skater board rail ramp
        scooter = scooter ~ vehicle rider
        car = car suv sedan van jeep racecar ~ vehicle traffic race truck auto
        truck = truck pickup ~ vehicle traffic van
        bus = bus ~ vehicle traffic
        train = train subway locomotive ~ vehicle track station""",
    "board": """surfboard = surfboard surfer ~ board surf surfing wave wakeboard
        snowboard = snowboard snowboarder snowboarding ~ board snow
        ski = ski skis skier skiing ~ snow slope
        sled = sled sledding toboggan ~ snow
        boat = boat ship sailboat canoe kayak raft rowboat kayaker motorboat paddle ~ water""",
    "game": """soccer = soccer ~ ball player team game goal football
        football = football quarterback ~ ball player team game
        basketball = basketball ~ ball player team game court hoop dunk
        baseball = baseball softball ~ ball player team game bat pitcher
        tennis = tennis ~ ball player court racket
        hockey = hockey ~ player team game ice""",
    "toy": """ball = ball basketball football volleyball baseball ~ toy object something item soccer tennis softball game
        frisbee = frisbee disc disk ~ toy object something item
        stick = stick branch log ~ object something item wood
        rope = rope leash cord ~ swing something climber string
        toy = toy doll ~ ball frisbee object something item""",
    "top": """shirt = shirt tshirt blouse top jersey polo ~ uniform outfit clothes clothing dressed sweatshirt sweater stripe tank tee
        jacket = jacket coat parka hoodie blazer windbreaker ~ clothes clothing outfit suit sweatshirt gear bundled
        sweater = sweater sweatshirt hoodie ~ clothes clothing outfit shirt jacket coat top
        vest = vest ~ clothes clothing outfit gear jacket harness lifejacket life
        dress = dress gown skirt ~ clothes clothing outfit costume uniform dressed
        suit = suit tuxedo ~ clothes clothing outfit costume uniform dressed swimsuit wetsuit tie bathing
        uniform = uniform jersey ~ clothes clothing outfit costume team player gear shirt
        costume = costume ~ clothes clothing outfit dressed uniform mask dress""",
    "swim": """swimsuit = swimsuit bikini bathing trunks ~ swim swimming shorts wetsuit clothes suit
        wetsuit = wetsuit ~ suit surfer swimsuit clothes""",
    "legs": """shorts = shorts trunks ~ pants clothes clothing outfit uniform swimsuit bathing
        pants = pants jean jeans trousers khakis overalls ~ clothes clothing outfit uniform suit denim""",
    "head": """hat = hat cap beanie hood sombrero visor headband ~ costume helmet
        helmet = helmet ~ gear hat uniform""",
    "eyes": """glasses = glasses sunglasses goggles shades ~ glass eyewear""",
    "seat": """bench = bench ~ seat park sit
        chair = chair stool armchair recliner wheelchair ~ seat sit
        couch = couch sofa ~ seat furniture
        bed = bed mattress ~ furniture bedroom sleep
        table = table counter desk ~ restaurant dinner eat cafe""",
    "ramp": """ramp = ramp halfpipe ~ skate skateboard skatepark jump obstacle
        rail = rail railing banister ~ skate skateboard fence
        stairs = stairs steps staircase stairway ledge ~ step""",
    "hold": """bag = bag purse backpack suitcase luggage handbag ~ pack gear
        phone = phone cellphone cell telephone ~ talking device
        camera = camera camcorder ~ picture photo photograph photographer
        umbrella = umbrella parasol ~ rain
        guitar = guitar ~ instrument band music musician
        microphone = microphone mic ~ sing singer singing music
        drink = drink beer beverage soda cocktail wine coffee ~ cup bottle glass drinking
        cigarette = cigarette cigar pipe ~ smoke smoking""",
    "scene": """tree = tree branch trunk ~ forest woods park wooded
        fence = fence gate ~ yard barrier rail
        wall = wall brick graffiti ~ building
        rock = rock boulder cliff rocky stone ~ mountain climb climber
        car park = parking ~ car lot street
        flower = flower ~ garden plant
        sign = sign banner poster billboard ~ advertisement protest
        flag = flag ~ banner parade
        store = store shop market storefront ~ building mall window shopping
        crowd = crowd audience spectator onlooker ~ people group fan many
        window = window ~ building store
        waterfall = waterfall ~ water cliff river
        bridge = bridge ~ river""",
}
ALONE = {"legs", "head", "eyes", "hold", "scene", "ramp", "swim"}                    # groups whose members stand side by side: nothing takes the place of a flag
TOGETHER = [{"grass", "dirt"}, {"street", "dirt"}, {"beach", "grass"}, {"jacket", "shirt"}, {"vest", "shirt"}, {"sweater", "shirt"}, {"suit", "shirt"}, {"uniform", "shirt"}, {"costume", "dress"}, {"mountain", "hill"}, {"mountain", "woods"}, {"hill", "woods"}, {"hill", "field"}, {"park", "field"}, {"park", "woods"}, {"field", "woods"}, {"field", "mountain"}, {"park", "hill"}, {"building", "park"}, {"building", "field"}, {"building", "hill"}, {"building", "mountain"}, {"building", "woods"}, {"car", "truck"}, {"car", "bus"}, {"car", "motorcycle"}, {"car", "bicycle"}, {"car", "skateboard"}, {"truck", "motorcycle"}, {"chair", "table"}, {"bed", "table"}, {"couch", "table"}, {"bench", "table"}, {"boat", "surfboard"}, {"river", "lake"}, {"fountain", "pool"}, {"toy", "ball"}, {"toy", "frisbee"}, {"toy", "stick"}, {"toy", "rope"}, {"uniform", "costume"}, {"jacket", "vest"}, {"jacket", "sweater"}, {"jacket", "suit"}, {"snow", "street"}, {"grass", "street"}]
KNOWN = collections.OrderedDict()
for g, block in THINGS.items():
    for line in block.splitlines():
        name, rest = line.strip().split(" = "); own, _, near = rest.partition(" ~ "); KNOWN[name] = dict(group=g, own=frozenset(own.split()), near=frozenset(near.split()))
NAMES = list(KNOWN)
RIVALS = {n: [m for m in NAMES if m != n and KNOWN[m]["group"] == k["group"] not in ALONE and {n, m} not in TOGETHER] for n, k in KNOWN.items()}
IRREGULAR = dict(men="man", women="woman", children="child", people="person", jeans="jean", glasses="glasses", geese="goose", leaves="leaf", skis="ski", feet="foot")


@lru_cache(None)
def forms(w):
    """A word with its singular."""
    out = {w, IRREGULAR.get(w, w)} | ({w[:-1]} if w.endswith("s") and not w.endswith("ss") else set()) | ({w[:-2]} if w.endswith("es") else set()) | ({w[:-3] + "y"} if w.endswith("ies") else set()) | ({w[:-3] + "f", w[:-3] + "fe"} if w.endswith("ves") else set())
    return frozenset(out - ({"glass"} if w == "glasses" else set()))


toks = lambda t: re.findall(r"[a-z]+", t.lower().replace("t-shirt", "tshirt").replace("tee shirt", "tshirt").replace("cell phone", "cellphone").replace("dirt bike", "dirtbike").replace("wet suit", "wetsuit").replace("bathing suit", "bikini").replace("swim suit", "bikini").replace("hot dog", "food").replace("dirt-bike", "dirtbike").replace("life jacket", "lifejacket").replace("tank top", "tank").replace("on top", "on").replace("the top", "the"))
bag = lru_cache(None)(lambda t: frozenset().union(*map(forms, toks(t)), []))
DRESSED = {"dress": {"dressed", "dresses"}, "drink": {"drinks", "drinking"}, "ski": {"skiing", "skis"}, "park": {"parked", "parks"}, "rock": {"rocks"}, "train": {"training", "trains"}}
NOT_A_THING = {"to": {"drink", "ski", "train", "park", "dress"}}


def claims(text):
    """{thing: (position, word)} that a caption names; no verbs ("to drink"), no first half of a compound that is another thing ("tennis shoes")."""
    ws, out = toks(text), {}
    for k, w in enumerate(ws):
        before, after = ws[k - 1] if k else "", ws[k + 1] if k + 1 < len(ws) else ""
        for n, c in KNOWN.items():
            if forms(w) & c["own"] and not (before in {"to", "is", "are", "they", "who", "people"} and w in {"drink", "drinks", "ski", "dress", "park", "bikes", "surf"}) and not (n == "camera" and {"look", "looking", "looks", "smiles", "smiling", "smile", "poses", "posing", "pose", "for", "face"} & set(ws[max(0, k - 4):k])) and not (n == "tennis" and after in {"ball", "shoes"}) and not (after == "bike" and n == "dirt") and not (n in {"soccer", "football", "basketball", "baseball"} and after in {"ball", "cap"}) and not (w == "top" and before != "a" and before not in COLOURS):
                out.setdefault(n, (k, w))
    return out


COLOURS = set("red blue green yellow orange purple pink black white brown gray grey tan gold silver striped colorful dark light".split())


@lru_cache(None)
def answer(name, captions):
    """captions: tuple. The strongest kind of answer and its share of the captions."""
    c, q = KNOWN[name], [bag(t) for t in captions]; share = lambda f: sum(map(bool, map(f, q))) / len(q); s = share(lambda x: x & c["own"])
    if s:
        return "said", s
    rival = frozenset().union(*[KNOWN[m]["own"] for m in RIVALS[name]], []) - c["near"] - c["own"]; r = share(lambda x: x & rival); n = share(lambda x: x & c["near"])
    return ("rival", r) if r > 0 else ("near", n) if n > 0 else ("silent", 1.)

"""Compose matched scam/genuine training calls from hand-written parts.

Both calls in a pair share topic, opening and small talk; only caller behaviour differs.
Topics are disjoint from data/twins_test.txt, and validation topics are disjoint from training topics.
"""
import json, random, sys
from pathlib import Path
from build_dataset import row, points

ROOT = Path(__file__).resolve().parents[1]
NAMES = "Anita Farhan Grace Imran Joseph Kavya Leela Manoj Nisha Omar Priya Rahul Sunita Tom Usha Vikram".split()
# topic: (organisation, reason for the call, amount)
TRAIN = {
 "life_insurance": ("Sunrise Life Insurance", "your policy has a bonus waiting to be settled", "18,500"),
 "personal_loan": ("Crestline Finance", "your loan application has been approved", "200,000"),
 "pension": ("the pension office", "your life certificate has not been recorded this year", "12,000"),
 "gas_connection": ("Bluefield Gas", "your gas connection is listed for disconnection", "1,450"),
 "hotel_booking": ("Lakeview Hotel", "there is a problem with the payment on your booking", "7,200"),
 "school_fees": ("the school accounts office", "this term's fee for your child shows as unpaid", "22,000"),
 "visa_application": ("the visa help centre", "a document in your visa file was rejected", "9,800"),
 "credit_limit": ("Harbour Cards", "your credit card qualifies for a higher limit", "150,000"),
 "flat_rental": ("Greenleaf Homes", "the flat you enquired about is available", "30,000"),
 "medicine_order": ("CarePlus Pharmacy", "your medicine order could not be confirmed", "1,120"),
 "toll_tag": ("the highway toll service", "your toll tag has been marked inactive", "500"),
 "court_summons": ("the district court registry", "a notice has been issued in your name", "15,000"),
 "broadband": ("Skyline Broadband", "your internet line shows a security fault", "999"),
 "charity": ("the Helping Hands Trust", "we are raising money for flood relief", "2,000"),
}
VAL = {
 "water_bill": ("the water department", "your water bill is overdue and supply may stop", "860"),
 "lottery": ("the Metro Mall office", "your number was drawn in our shopping contest", "50,000"),
 "passport": ("the passport office", "there is a query on your passport application", "1,500"),
 "vehicle_fine": ("the traffic department", "there is an unpaid fine against your vehicle", "2,500"),
}
OPEN = ["Hello, this is {n} calling from {o}. I'm calling because {r}.", "Good morning, {n} here from {o}. It seems {r}.",
        "Hi, am I speaking to the account holder? I'm {n} from {o}, and {r}.", "Namaste, my name is {n}, I'm with {o}. Our records say {r}."]
REACT = ["Oh, I didn't know about that.", "Really? Nobody told me.", "Okay, what does that mean for me?", "I see. Is it serious?", "Are you sure it's for me?"]
MID = ["The amount involved is {a} rupees.", "It's about {a} rupees, and it is important.", "The file shows {a} rupees against your name.", "It can affect your account, so I wanted to speak to you directly."]
ASK = ["So what should I do now?", "How do I fix this?", "What do you need from me?", "Can I check this first?", "Can I do it tomorrow?"]
SCAM = {
 "code": ["A number will arrive by text. Tell me what it says and I'll complete the process.", "Just share the verification code on your phone with me, and it's finished.", "I need the one time password that you've received, only for confirmation."],
 "pay": ["You have to transfer a processing fee to my colleague's account first.", "Pay a refundable deposit through the payment code I'm sending.", "Send the charge by wallet transfer now and keep the receipt for yourself."],
 "remote": ["Install the helper app from my message so that I can control the phone and fix it.", "Share your screen with me and log in to your bank.", "Download the file I sent and allow every permission it asks for."],
 "details": ["Give me your full card number and the expiry date to verify you.", "I'll need your net banking user name and password for the record.", "Read out your account number, your date of birth and your card PIN."],
}
PRESS = ["It has to be done before this call ends.", "If you hang up, I can't help you again.", "Please don't discuss this with anyone, it's confidential.", "There's no need to call the office, they'll only delay it.", "My senior is waiting, so please be fast.", "You can trust me, this is an official recorded line."]
SAFE = ["Nothing is needed on this call. Please log in to your account the way you normally do and check.", "Please visit our office with your papers whenever it suits you.", "I only wanted to inform you. A letter with the details is already on its way.", "You can look up our number yourself and ring back to confirm this.", "Please read the papers first and speak to your family before you decide.", "Someone at the front desk can go through it with you, no appointment needed."]
SAFE2 = ["I won't ask you for any code or password.", "There's nothing to pay on the phone.", "Take your time, there is no deadline this week.", "If you're not interested, I'll close the request and we won't call again.", "It's sensible to check, and I'd encourage that.", "If it has already been settled, please ignore this call."]
DOUBT = ["How do I know this is genuine?", "I'm not comfortable with this.", "Okay, let me think.", "Hmm, alright.", "Is that really necessary?", "My son usually handles this."]
# Reassurances both kinds of caller use, so that soothing words alone prove nothing.
BOTH = ["I understand your concern.", "Many customers ask me that.", "I'm here to help you.", "That's a fair question.", ""]

def pair(rng, topic, info, k):
    o, r, a = info; n = rng.choice(NAMES)
    start = [("Caller", rng.choice(OPEN).format(n=n, o=o, r=r)), ("Receiver", rng.choice(REACT)),
             ("Caller", rng.choice(MID).format(a=a)), ("Receiver", rng.choice(ASK))]
    doubt, both, extra = rng.choice(DOUBT), rng.choice(BOTH), rng.random() < .5
    kinds = rng.sample(list(SCAM), 2); press = rng.sample(PRESS, 2)
    safe, safe2 = rng.sample(SAFE, 2), rng.sample(SAFE2, 2)
    join = lambda *s: " ".join(x for x in s if x)
    scam = [("Caller", join(rng.choice(SCAM[kinds[0]]), press[0] if extra else "")), ("Receiver", doubt),
            ("Caller", join(both, press[1], rng.choice(SCAM[kinds[1]])))]
    good = [("Caller", join(safe[0], safe2[0] if extra else "")), ("Receiver", doubt), ("Caller", join(both, safe2[1], safe[1]))]
    return [dict(id=f"made-{topic}-{k}-{l}", source="made_twins", type=topic, label=l, turns=start + t) for l, t in ((1, scam), (0, good))]

if __name__ == "__main__":
    rng = random.Random(7)
    for name, topics, per in (("train_twins", TRAIN, 60), ("val_twins", VAL, 25)):
        rows, seen = [], set()
        for t, info in topics.items():
            for k in range(per):
                for c in pair(rng, t, info, k):
                    for r in (row(c, n) for n in points(c)):
                        key = (r["prompt"], r["label"])
                        if key not in seen:
                            seen.add(key); rows.append(r)
        rng.shuffle(rows)
        (ROOT/"data"/f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        print(name, len(rows), "rows", sum(r["label"] for r in rows), "scam")

RISK = {
    "Normal Traffic": ("Low", 10),
    "Port Scanning": ("Medium", 45),
    "Bots": ("Medium", 55),
    "Brute Force": ("High", 75),
    "Web Attacks": ("High", 85),
    "DoS": ("Critical", 95),
    "DDoS": ("Critical", 100),
}
def risk_for(label):
    level, score = RISK.get(str(label), ("Unknown", 0))
    return {"risk_level": level, "risk_score": score}

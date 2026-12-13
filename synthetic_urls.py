"""Generator URL-i z threat modelu: domeny podszywające się pod banki (8 technik) i legalne URL-e.

Kolumna `technique` pozwala sprawdzić, które ataki model wykrywa, a które przepuszcza.
"""

import random
import unicodedata

import pandas as pd
from faker import Faker

from features import normalize_url

BRANDS = [("pkobp", "pkobp.pl"), ("ipko", "ipko.pl"), ("mbank", "mbank.pl"), ("santander", "santander.pl"),
          ("ing", "ing.pl"), ("pekao", "pekao.com.pl"), ("millennium", "bankmillennium.pl"),
          ("alior", "aliorbank.pl"), ("paypal", "paypal.com"), ("revolut", "revolut.com")]
# Prawdziwe ścieżki banków zawierają też "login", żeby samo słowo nie zdradzało etykiety.
LEGIT_BANK_PATHS = ["", "kontakt", "klienci-indywidualni/konta", "klienci-indywidualni/karty", "firmy/kredyty",
                    "o-banku/aktualnosci", "logowanie", "login", "pomoc/bezpieczenstwo", "oferta/lokaty"]
PHISHING_KEYWORDS = ["login", "logowanie", "verify", "weryfikacja", "secure", "account", "konto", "update",
                     "aktualizacja", "blokada", "doplata", "sesja", "token", "auth", "potwierdz", "odblokuj"]
ATTACKER_TLDS = ["xyz", "top", "online", "info", "ru", "cn", "tk", "click", "shop", "site", "com", "net"]
FREE_HOSTING = ["000webhostapp.com", "weebly.com", "firebaseapp.com", "netlify.app", "glitch.me", "duckdns.org"]
HOMOGLYPHS = {"o": "0", "l": "1", "i": "1", "e": "3", "a": "4", "s": "5", "m": "rn"}
PHISHING_TECHNIQUES = ["typosquat", "homoglyph", "subdomain_abuse", "combosquat", "ip_host", "at_sign",
                       "free_hosting", "open_redirect"]
LEGIT_TECHNIQUES = ["faker_generic", "real_bank"]


class SyntheticUrlGenerator:
    def __init__(self, seed=42):
        self.rng = random.Random(seed)
        # Osobny Faker na locale: Faker(["pl_PL", "en_US"]) losuje locale globalnym `random`,
        # przez co ten sam seed dawał różne dane.
        self.fakers = [Faker(locale) for locale in ("pl_PL", "en_US")]
        for offset, faker in enumerate(self.fakers):
            faker.seed_instance(seed + offset)

    @property
    def fake(self):
        return self.rng.choice(self.fakers)

    def _scheme(self, https_prob):
        return "https" if self.rng.random() < https_prob else "http"

    def _word(self):
        word = self.fake.word().lower().replace("ł", "l")
        return unicodedata.normalize("NFKD", word).encode("ascii", "ignore").decode()  # host musi być ASCII

    def _attacker_domain(self):
        return f"{self._word()}{self.rng.choice(['', '-', '24', 'pl'])}{self._word()}.{self.rng.choice(ATTACKER_TLDS)}"

    def _phish_path(self):
        path = "/".join(self.rng.sample(PHISHING_KEYWORDS, k=self.rng.randint(1, 3)))
        if self.rng.random() < 0.5:
            path += self.rng.choice([".php", ".html", ".aspx", "/index.php"])
        if self.rng.random() < 0.5:
            path += f"?session={self.fake.sha1()[: self.rng.randint(8, 32)]}"
        return path

    def legit_faker_generic(self):
        url = self.fake.url().rstrip("/")
        roll = self.rng.random()
        if roll < 0.4:
            url += "/" + self.fake.uri_path()
        elif roll < 0.7:
            url += "/" + self.fake.slug()
        if self.rng.random() < 0.2:
            url += f"?{self._word()}={self.rng.randint(1, 9999)}"
        return url

    def legit_real_bank(self):
        domain = self.rng.choice(BRANDS)[1]
        host = domain if self.rng.random() < 0.3 else f"www.{domain}"
        url = f"https://{host}/{self.rng.choice(LEGIT_BANK_PATHS)}"
        roll = self.rng.random()
        if roll < 0.4:
            url = url.rstrip("/") + "/" + self.fake.slug()
        elif roll < 0.7:
            url += f"?utm_source={self.rng.choice(['newsletter', 'google', 'facebook'])}&utm_campaign={self.fake.slug()}"
        return url

    def phish_typosquat(self):
        name, _, tld = self.rng.choice(BRANDS)[1].partition(".")
        typo = name
        while typo == name:  # podmiana może wylosować tę samą literę
            chars = list(name)
            i = self.rng.randrange(len(chars))
            op = self.rng.choice(["drop", "double", "swap", "replace"])
            if op == "drop" and len(chars) > 3:
                del chars[i]
            elif op == "swap" and i < len(chars) - 1:
                chars[i], chars[i + 1] = chars[i + 1], chars[i]
            elif op == "replace":
                chars[i] = self.rng.choice("abcdefghijklmnopqrstuvwxyz")
            else:
                chars.insert(i, chars[i])
            typo = "".join(chars)
        return f"{self._scheme(0.6)}://{typo}.{tld}/{self._phish_path()}"

    def phish_homoglyph(self):
        name, _, tld = self.rng.choice(BRANDS)[1].partition(".")
        candidates = [i for i, c in enumerate(name) if c in HOMOGLYPHS]
        if candidates:
            i = self.rng.choice(candidates)
            name = name[:i] + HOMOGLYPHS[name[i]] + name[i + 1:]
        else:
            name += "-pl"
        return f"{self._scheme(0.7)}://{name}.{tld}/{self._phish_path()}"

    def phish_subdomain_abuse(self):
        domain = self.rng.choice(BRANDS)[1]
        return f"{self._scheme(0.7)}://www.{domain}.{self._attacker_domain()}/{self._phish_path()}"

    def phish_combosquat(self):
        token = self.rng.choice(BRANDS)[0]
        kw = self.rng.choice(PHISHING_KEYWORDS)
        sep = self.rng.choice(["-", "", "."])
        first, second = (token, kw) if self.rng.random() < 0.5 else (kw, token)
        return f"{self._scheme(0.5)}://{first}{sep}{second}.{self.rng.choice(ATTACKER_TLDS)}/{self._phish_path()}"

    def phish_ip_host(self):
        token = self.rng.choice(BRANDS)[0]
        port = self.rng.choice(["", ":8080", ":8443", ":81"])
        return f"http://{self.fake.ipv4_public()}{port}/{token}/{self._phish_path()}"

    def phish_at_sign(self):
        domain = self.rng.choice(BRANDS)[1]
        return f"{self._scheme(0.5)}://www.{domain}@{self._attacker_domain()}/{self._phish_path()}"

    def phish_free_hosting(self):
        token = self.rng.choice(BRANDS)[0]
        sub = f"{token}{self.rng.choice(['-', ''])}{self._word()}{self.rng.randint(1, 999)}"
        return f"https://{sub}.{self.rng.choice(FREE_HOSTING)}/{self._phish_path()}"

    def phish_open_redirect(self):
        target = f"{self._attacker_domain()}/{self.rng.choice(PHISHING_KEYWORDS)}"
        param = self.rng.choice(["url", "redirect", "next", "goto", "r"])
        return f"https://{self.fake.domain_name()}/out?{param}=http%3A%2F%2F{target}"

    def generate(self, n):
        """n unikalnych URL-i (po normalizacji), połowa phishing; techniki przydzielane po kolei."""
        rows, seen = [], set()
        for count, techniques, prefix, label in [(n - n // 2, LEGIT_TECHNIQUES, "legit", 0),
                                                 (n // 2, PHISHING_TECHNIQUES, "phish", 1)]:
            produced = attempt = 0
            while produced < count:
                attempt += 1
                technique = techniques[attempt % len(techniques)]
                url = getattr(self, f"{prefix}_{technique}")()
                if normalize_url(url) not in seen:
                    seen.add(normalize_url(url))
                    rows.append((url, label, technique))
                    produced += 1
        df = pd.DataFrame(rows, columns=["url", "is_phishing", "technique"])
        return df.sample(frac=1, random_state=self.rng.randint(0, 2**31 - 1)).reset_index(drop=True)


def generate_dataset(n=2000, seed=42):
    return SyntheticUrlGenerator(seed).generate(n)

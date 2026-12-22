"""
Asetukset: pisteytys, mallin parametrit ja roolien oletusajat.
Kaikki "säätönupit" ovat tässä tiedostossa; laskentakoodiin ei tarvitse koskea.
"""

# ---------------------------------------------------------------------------
# Pisteytys (suomenkieliset nimet kuvakaappauksesta kommenteissa)
# ---------------------------------------------------------------------------
SCORING = {
    # Kenttäpelaajat
    "goal": 8.5,                # Pelaaja tekee maalin
    "assist": 5.0,              # Pelaajan syöttöpiste
    "sh_point_bonus": 2.0,      # Maali/syöttö alivoimalla -bonus (per SH-maali tai SH-syöttö)
    "shot_on_goal": 1.5,        # Laukaus maalia kohti
    "shots_5plus_bonus": 3.0,   # Vähintään 5 laukausta
    "blocked_shot": 1.3,        # Blokattu laukaus
    "blocks_3plus_bonus": 3.0,  # 3+ estettyä laukausta
    "shootout_goal": 1.5,       # Maali rangaistuslaukauskilpailussa
    "points_3plus_bonus": 3.0,  # 3+ pistettä
    "hat_trick_bonus": 3.0,     # Hattutemppubonus
    # Maalivahdit
    "g_win": 6.0,               # Voitto (myös jatkoaika / voittolaukauskilpailu)
    "g_otl": 2.0,               # Jatkoaikatappio
    "g_goal_against": -3.5,     # Päästetty maali
    "g_save": 0.7,              # Torjunta
    "g_saves_35plus_bonus": 3.0,  # 35+ torjuntaa
    "g_shutout": 4.0,           # Nollapeli (vain jos pelasi koko ottelun)
}

# ---------------------------------------------------------------------------
# Kausipainot: [nykyinen kausi, edellinen, sitä edellinen]
# ---------------------------------------------------------------------------
W_RATES = [1.5, 0.6, 0.3]     # tehojen kausipainot (nykykausi, viime kausi, sitä edellinen); kalibroitu oikealla datalla (calibrate_real.py)
W_TOI = [3.5, 0.5, 0.15]      # VANHA asetus: käytetään vain, jos W_TOI_PRIOR puuttuu (edellisten kausien painot = W_TOI[1:])
# Jäähyaika: nykykauden paino riippuu pelimäärästä, w = pelit / (pelit + TOI_K_GAMES).
# K=5: 5 peliä -> 50 %, 10 -> 67 %, 20 -> 80 %. Pienempi K = nykykausi painaa nopeammin.
TOI_K_GAMES = 3
W_TOI_PRIOR = [0.5, 0.15]     # edellisten kausien painot pelimäärän mukaan (viime kausi, sitä edellinen)
W_TEAM = [3.5, 0.0, 0.0]      # joukkuetason tilastojen painot
W_GOALIE = [2.5, 0.6, 0.3]    # maalivahtien painot

# ---------------------------------------------------------------------------
# Regressio keskiarvoon (Bayes-tyyppinen kutistus)
# k = "kuinka monta minuuttia keskimääräistä pelaajaa" lisätään otokseen
# ---------------------------------------------------------------------------
SHRINK_MIN = {
    "sog":    {"ES": 300, "PP": 160, "SH": 160},
    "assist": {"ES": 1100, "PP": 250, "SH": 1000},
    "block":  {"ES": 300, "PP": 30, "SH": 100},
}
# Maalinteko = laukaukset x konversio. Konversio kutistetaan ensin pelaajan
# xG/laukaus -arvoon ja sitten sen kautta positioryhmän keskiarvoon.
# (K_xg, K_goals) laukauksina per tilanne.
CONV_K = {"ES": (160, 400), "PP": (60, 120), "SH": (40, 60)}   # kalibroitu oikealla datalla

K_TEAM_GAMES = 12             # joukkuetilastoihin lisättävät "keskimääräiset" pelit
ATK_XG_WEIGHT = 0.9           # hyökkäysluokitus = 0.9 xGF + 0.1 GF
K_GOALIE = 45                 # maalivahdin GA/xGA-suhteen kutistus (maaleina)

# Oletus blokit / 60 min jos MoneyPuckin sarake puuttuu
DEFAULT_BLK60 = {"C": 2.0, "W": 1.8, "D": 5.6}

# ---------------------------------------------------------------------------
# Roolien oletusjäähyajat (minuuttia / ottelu). Käytetään, kun Daily Faceoffin
# rooli tiedetään; sekoitetaan pelaajan oman historian kanssa (ROLE_ALPHA).
# ---------------------------------------------------------------------------
ES_TOI_F = {1: 14.0, 2: 12.8, 3: 11.2, 4: 8.8}
ES_TOI_D = {1: 17.8, 2: 16.4, 3: 13.8}
PP_TOI = {"F": {1: 3.1, 2: 1.4, 0: 0.25}, "D": {1: 3.1, 2: 1.4, 0: 0.30}}
SH_TOI = {"F": {1: 1.9, 2: 1.0, 0: 0.10}, "D": {1: 2.6, 2: 1.6, 0: 0.15}}
ROLE_ALPHA = 0.15             # roolin paino, kun DFO-rooli vastaa pelaajan historiallista roolia (pieni = tähteä ei vedetä keskiarvoon)
ROLE_ALPHA_CHANGE = 0.4       # roolin paino, kun rooli on MUUTTUNUT (esim. nousu 2. -> 1. ylivoimalle)
DTD_AVAIL = 0.28              # "day-to-day" -pelaajan todennäköisyys pelata

# Rangaistuslaukauskilpailu: osuus 3 yrittäjästä ketjun mukaan ja konversio
SO_ATT = {1: 0.45, 2: 0.40, 3: 0.15, 4: 0.02, 0: 0.0}
SO_CONV = 0.33

# ---------------------------------------------------------------------------
# Jakaumaparametrit (negatiivinen binomi: Var = mu + mu^2 / r; pieni r = leveä)
# ---------------------------------------------------------------------------
SOG_R = 30.0
BLK_R = 6.0                   # ottelukohtainen data 2025-26 (oli 10)
PTS_R = 12.0                  # ottelukohtainen data 2025-26 (oli 20)
GA_R = 100.0
SV_R = 200.0

# ---------------------------------------------------------------------------
# Ottelumalli
# ---------------------------------------------------------------------------
HFA = 0.04                    # kotietu maaliodottamissa (+4 % / -4 %)
OT_WEIGHT = 0.5               # jatkoaikavoiton kallistuma maalisuhteen mukaan
TIE_INFLATION = 1.5           # Poisson aliarvioi tasapelit; ~23 % NHL-otteluista menee jatkoajalle
ENG_SHARE = 0.045             # tyhjiin maaleihin menevä osuus maaleista (ei maalivahdin piikkiin)
FULL_GAME_PROB = 0.94         # todennäköisyys, ettei aloittava maalivahti vaihdu
WIN_CREDIT = 0.985            # voittopisteen "kirjautuminen" aloittavalle maalivahdille

# Aloittajatodennäköisyys: DFO:n ensimmäiseksi merkitty maalivahti
DFO_STARTER_P = 0.80
DFO_BLEND = 0.60              # DFO:n paino vs kauden aloitusosuus

# Jos DFO-sivu jäsentyi, mutta pelaaja ei ole kokoonpanossa (ei vammalistalla): todennäköisyys pelata
NOT_IN_LINEUP_AVAIL = 0.10

# ---------------------------------------------------------------------------
# Regressio vertaisryhmään: tähdet kutistetaan muiden samantasoisten pelaajien keskiarvoon
# (positio + jäähyaikataso), ei kaikkien pelaajien keskiarvoon.
# ---------------------------------------------------------------------------
USE_PEER_PRIORS = True
PEER_MIN_POOL_MIN = 3000      # vertaisryhmän vähimmäiskoko (painotettuja jäähyaikaminuutteja), muuten positiokeskiarvo
# Tasorajat (min / ottelu): tasakenttä ja ylivoima, hyökkääjät (F) ja puolustajat (D)
TIER_CUTS = {"F": {"ES": (11.5, 13.5, 15.5), "PP": (0.8, 2.0, 3.0)},
             "D": {"ES": (16.0, 18.5), "PP": (0.8, 2.0)}}

# Roolien oletusminuutit kalibroidaan joka ajolla tämän kauden datasta (DFO-roolissa olevien todellinen jäähyaika),
# kutistettuna yllä oleviin oletuksiin (ROLE_CAL_K "pelaajaa"). Pelaajalla oltava vähintään ROLE_CAL_MIN_GP peliä.
CALIBRATE_ROLE_MINUTES = True
ROLE_CAL_K = 8
ROLE_CAL_MIN_GP = 3

# Regression voimakkuus datasta (empiirinen Bayes): kutistusvakio k = otoskohina / todellinen pelaajien välinen vaihtelu,
# arvioituna edellisen kauden datasta vertaisryhmittäin. Rajattu välille [0.25, 4] x SHRINK_MIN. False = käytä SHRINK_MIN.
EB_SHRINK = False             # testimaailmassa ei parantanut (RMSE 0.314 -> 0.330); kokeile omalla datalla
EB_DISPERSION = 1.15          # laskurit hajoavat hieman Poissonia enemmän

# Vastustajan erikoistilanteet (MoneyPuck teams.csv: 5on4 / 4on5 -rivit):
#  * ylivoima-aika kerrotaan vastustajan alivoima-ajan suhteella liigaan (jäähyherkkä vastustaja = enemmän ylivoimaa)
#  * alivoima-aika kerrotaan vastustajan ylivoima-ajan suhteella
#  * ylivoiman syötöt/konversio kerrotaan vastustajan alivoiman xGA/60-suhteella (suhteessa sen yleiseen puolustukseen)
USE_SPECIAL_TEAMS = True
ST_FACTOR_CAP = (0.8, 1.25)   # kertoimien ala- ja yläraja
SG_START_P = {"confirmed": 1.0, "likely": 0.88, "expected": 0.88, "probable": 0.88, "unconfirmed": 0.75}

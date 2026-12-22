# NHL Fantasy -pisteodottamamalli

Laskee jokaiselle fantasy-pelaajalle (kenttäpelaajat ja maalivahdit) **odotetut pisteet ottelua ja ottelukierrosta kohti**
annetulla pisteytyksellä. Ajettavissa päivittäin: malli hakee tuoreet tilastot, otteluohjelman, kokoonpanot ja
rakentaa odotusarvot uudelleen.

## Pikaohje

```bash
pip install -r requirements.txt
python model.py --check-sources                       # testaa, että datalähteet vastaavat
python model.py --players players.csv --start 2026-10-12 --end 2026-10-18
```

Tulokset kansioon `output/`:

| Tiedosto | Sisältö |
|---|---|
| `expected_points_rounds.csv` | Yksi rivi / pelaaja / kierros: `e_pts` (kierroksen odotus), `games`, `e_pts_per_game`, `e_pts_per_price`, sijoitukset (`rank_round`, `rank_pos`) |
| `expected_points_per_game.csv` | Ottelukohtaiset odotukset ja komponentit (maalit, syötöt, laukaukset, blokit, bonukset, maalivahdin voitto-/GA-/torjuntapisteet) |
| `history/expected_points_<pvm>.csv` | Päiväkohtainen kopio (seuraa ennusteiden muutoksia ja tee myöhemmin takautuva arviointi) |
| `expected_points.xlsx` | Vain `--xlsx`-valinnalla |

## Syötteet

| Valinta | Tarkoitus |
|---|---|
| `--players` | Fantasy-pelaajien CSV (sarakkeet kuten tiedostossasi: `PlayerID, Name, FName, Club, Position, Price, Lineup`) |
| `--start`, `--end` | Aikaväli (oletus: tänään + 6 pv). Otteluohjelma haetaan NHL:n API:sta |
| `--rounds` | CSV `round,start,end`, jos fantasy-kierrokset eivät ole tämän ajanjakson mittaisia (`examples/rounds_example.csv`) |
| `--win-probs` | CSV `date,home,away,p_home` – päiväkohtaiset voittotodennäköisyydet (ks. alla) |
| `--overrides` | CSV `PlayerID,availability,p_start` – vahvistetut aloittajat ja vammat käsin (`examples/overrides_example.csv`) |
| `--no-dfo` | Älä hae Daily Faceoffia (roolit päätellään pelkästä historiasta) |

Huom: CSV:n `Lineup`-sarake (`gameweek_off` jne.) on vientihetken tilannekuva eikä päivity. Malli **ei käytä sitä**;
pelaavat joukkueet tulevat otteluohjelmasta. Sarake kopioidaan tulokseen nimellä `csv_status`.

## Päivittäinen työnkulku

```
python odds_to_winprobs.py                                            # Pinnaclen kertoimet -> win_probs.csv
python model.py --players players.csv --start 2026-10-23 --end 2026-10-23 --win-probs win_probs.csv
python changes.py                                                     # mikä muuttui edellisestä ajosta ja miksi
python show.py --top 50 --html                                        # luettava lista selaimeen
python optimize.py --rules rules.json --alternatives 3 --html         # paras kokoonpano budjetilla, selaimeen
python compare_realized.py --top 30                                   # (viikoittain) malli vs. toteuma
```
Aja aamulla ja uudelleen ennen kierroksen lukitusta (vahvistetut maalivahdit `--overrides overrides.csv`).
Jokainen ajo tallentuu aikaleimalla kansioon `output/history/`, joten `changes.py` vertaa esim. aamun ja illan ajoa.

## Päivittäisfantasy (DFS) kauden pelin rinnalla

Sama malli laskee molemmat pelit; ne pidetään erillään omilla tiedostoillaan:

| | Kauden peli | Päivittäisfantasy |
|---|---|---|
| Pelaajat ja hinnat | `players.csv` | `players_daily.csv` (vaihda joka päivä) |
| Säännöt | `rules.json` | sama `rules.json`, tai `rules_daily.json` jos poikkeaa (budjetin voi antaa ajossa) |
| Pisteytys | `config.py` | sama, tai `config_daily.py` jos poikkeaa (vain poikkeavat asetukset) |
| Tulokset | `output\` | `output_daily\` |

Ajo: `run_dfs.bat` tai tämän päivän budjetilla `run_dfs.bat 50000`. Sama käsin:
```
python model.py --players players_daily.csv --days 1 --out output_daily --win-probs win_probs.csv
python changes.py --dir output_daily\history
python show.py --file output_daily\expected_points_rounds.csv --top 50 --html output_daily\top.html
python optimize.py --file output_daily\expected_points_rounds.csv --rules rules_daily.json --budget 50000 --alternatives 3
```
Lisää `--config config_daily.py` malliajoon, jos pisteytys poikkeaa (mallipohja `examples/config_daily_example.py`).

Pelaajatiedoston muoto tunnistetaan automaattisesti: sarakkeet suomeksi tai englanniksi (esim. Pelaaja/Player/Name,
Joukkue/Team/Club, Pelipaikka/Pos/Position, Hinta/Salary/Price), pilkku- tai puolipiste-erotin, koko nimi yhdessä
sarakkeessa ("Connor McDavid" tai "McDavid, Connor"), pelipaikat (C, LW, RW, W, F, D, G, KH, LH, P, MV, C/W ...),
hinnat ("7,5", "$5,400", "5 400 €") ja joukkueet (EDM, T.B, "Tampa Bay Lightning", "Lightning", "Nashville").
Tunnistamattomat rivit ohitetaan ja niistä tulostetaan varoitus.

## Kilpailuetua tuovat ominaisuudet

* **Roolien kalibrointi datasta** (`CALIBRATE_ROLE_MINUTES`): ketjujen ja ylivoima-/alivoimayksiköiden minuutit lasketaan
  joka ajolla tämän kauden datasta (DFO-roolissa olevien todellinen jäähyaika), ei arvatuista oletuksista. Ajo tulostaa
  kalibroidut minuutit.
* **Rooli vaikuttaa oikein** (`ROLE_ALPHA = 0.15`, `ROLE_ALPHA_CHANGE = 0.4`): pysyvässä roolissa olevan tähden omaa
  jäähyaikaa ei vedetä roolin keskiarvoon; roolimuutos (esim. nousu 1. ylivoimalle) näkyy heti.
* **Regressio vertaisryhmään** (`USE_PEER_PRIORS`): ks. oma kohtansa.
* **Vastustajan erikoistilanteet** (`USE_SPECIAL_TEAMS`): jäähyherkkää vastustajaa vastaan ylivoimaa on enemmän ja heikkoa
  alivoimaa vastaan ylivoimapisteitä tulee enemmän (MoneyPuckin 5on4/4on5-rivit, kutistettu, rajattu 0.8-1.25).
* **Markkinakertoimet** (`odds_to_winprobs.py`): Pinnaclen voittotodennäköisyydet otteluille.
* **Kokoonpanon optimointi** (`optimize.py` + `rules.json`, `--html` avaa kokoonpanot nettisivulle): taatusti paras kokoonpano budjetin, pelipaikkojen,
  joukkuerajan ja kapteenin sääntöjen mukaan, sekä vaihtoehtoiset kokoonpanot. TÄYTÄ OMAN PELISI SÄÄNNÖT
  (mallipohja `examples/rules_example.json`, arvot ovat esimerkkejä).
* **Muutosseuranta** (`changes.py`): suurimmat xPTS-muutokset edelliseen ajoon syineen (ketju, ylivoimayksikkö,
  pelaamistodennäköisyys, aloitustodennäköisyys, jäähyaika).

### Mitattu tarkkuus (testimaailma, jossa totuus tunnetaan; `python eval_synthetic.py`)

| Versio | RMSE (p/ottelu) | Tähtien harha | Korrelaatio |
|---|---|---|---|
| Kaksi versiota sitten (rooli aina 25 %) | 0.51 | +1.9 % | 0.958 |
| Edellinen versio (vertaisryhmä, rooli 0 / 0.5, kalibroimaton) | 0.88 | +11.2 % | 0.916 |
| Nykyinen (oletukset) | 0.32 | -1.1 % | 0.971 |

Testimaailma on synteettinen: se kertoo, että laskenta toimii ja mihin suuntaan muutokset vievät, mutta ei
todista tarkkuutta oikealla datalla. Datasta laskettu regressio (`EB_SHRINK`) EI parantanut testimaailmassa, joten se on
oletuksena pois päältä.

## Markkinakertoimet (Pinnacle) voittotodennäköisyyksiksi

Pinnaclen oma rajapinta on suljettu yleisöltä heinäkuusta 2025, joten hinnat haetaan The Odds API:sta
(the-odds-api.com, ilmainen taso 500 krediittiä/kk; yksi ajo = 1 krediitti). Palvelun dokumentaation mukaan Pinnaclen hinnat
tulevat julkiselta verkkosivulta ja voivat viivästyä. Tarvitset ilmaisen API-avaimen.

```
$env:ODDS_API_KEY="avaimesi"                  # PowerShell   (cmd: set ODDS_API_KEY=avaimesi)
python odds_to_winprobs.py                    # kirjoittaa win_probs.csv
python model.py --players players.csv --start 2026-10-23 --end 2026-10-23 --win-probs win_probs.csv
```

* Marginaali poistetaan (`--devig proportional` tai `power`). 2-tiemarkkina (voittaja jatkoaika mukaan) käytetään sellaisenaan.
  EU-kirjanpitäjät tarjoavat usein 3-tiemarkkinan (normaaliaika + tasapeli): tasapelin todennäköisyys jaetaan jatkoajalle
  (parempi joukkue hieman yli 50 %), jotta tulos vastaa mallin voittotodennäköisyyttä.
* Pelit, joille Pinnaclen hintaa ei löydy, saavat mallin oman arvion. `model.py` tulostaa, kuinka monelle ottelulle markkina-arvio löytyi.
* Aja haku mahdollisimman lähellä pelien alkua ja kun aloittavat maalivahdit on vahvistettu: hinta sisältää silloin tiedon aloittajista.
* Jos haluat toisen kirjanpitäjän: `--bookmaker avain` (The Odds API:n kirjanpitäjäavain).
* Totals-markkinaa (yli/alle) ei ole mukana: en voinut varmistaa, lasketaanko jatkoaika ja voittolaukauskilpailu mukaan.

## Jäähyajan ennuste

Ennuste lasketaan erikseen tasakentälle, ylivoimalle ja alivoimalle:

```
historia = w x nykykausi + (1 - w) x pohja          w = pelit / (pelit + TOI_K_GAMES)
pohja    = edellisten kausien jäähyaika (W_TOI_PRIOR); jos ei ole: Daily Faceoffin rooli, muuten oletusarvo
ennuste  = ROLE_ALPHA x rooli + (1 - ROLE_ALPHA) x historia          (jos rooli tiedossa)
```

* `TOI_K_GAMES = 5`: nykykauden paino on 5 pelin jälkeen 50 %, 10 pelin 67 % ja 20 pelin 80 %. Pieni tämän kauden otos
  (esim. 1-3 peliä, paluu loukkaantumisesta) ei yksin ohjaa ennustetta. Pienempi K = nykykausi painaa nopeammin.
* `ROLE_ALPHA` / `ROLE_ALPHA_CHANGE`: Daily Faceoffin roolin (ketju, ylivoima- ja alivoimayksikkö) paino. Jos rooli vastaa
  pelaajan historiallista roolia, käytetään `ROLE_ALPHA`:a (oletus 0: tähteä ei vedetä roolin keskimääräiseen oletusaikaan).
  Jos rooli on muuttunut (esim. nousu 2. -> 1. ylivoimalle), käytetään `ROLE_ALPHA_CHANGE`:a (oletus 0.5). Rooli luokitellaan
  historiaan sen mukaan, mitä roolin oletusaikaa (`ES_TOI_F`, `PP_TOI` jne.) pelaajan historiallinen jäähyaika lähinnä vastaa;
  oletusajat ovat arvioita, joten tarkista ne omasta datastasi.
* `W_TOI_PRIOR = [0.5, 0.15]`: viime kauden ja sitä edellisen kauden paino pelimäärän mukaan. Vanha `W_TOI`-asetus toimii
  edelleen (edellisten kausien painoina käytetään silloin `W_TOI[1:]`), mutta nykykauden painoa se ei enää ohjaa.

## Mallin tarkistus toteutuneilla pisteillä

`python compare_realized.py` (aja malliajon jälkeen) laskee tämän kauden toteutuneet pisteet MoneyPuckin datasta
samalla pisteytyksellä ja vertaa niitä mallin odotuksiin komponenteittain (maalit, syötöt, laukaukset, blokit, alivoima).
Tulostuu keskimääräinen ero ryhmittäin (top-N xPTS, kaikki, hyökkääjät, puolustajat) keskivirheineen sekä pelaajakohtainen taulukko.

* Luvut ovat keskiarvoja per ottelu kuluvan kauden pelatuista otteluista, eivät yksittäisen kierroksen pisteitä.
  `--player McDavid` erittelee yhden pelaajan laskurit (ottelut, maalit, syötöt, laukaukset, blokit) ja pisteet, jotta ne voi
  tarkistaa platformin kausitilastoja vastaan. MoneyPuckin data päivittyy yöllä, joten viimeisin ottelu voi puuttua.
* Kynnysbonuksia (5+ laukausta, 3+ pistettä, hattutemppu jne.) ei voi laskea kausisummista, joten ne on jätetty pois
  vertailun MOLEMMILTA puolilta. Maalivahtien toteumaa ei lasketa (MoneyPuckin kausidatassa ei ole voittoja/nollapelejä).
* Yksittäisen pelaajan ero on pitkälti satunnaisuutta 10 pelin otoksessa. Merkitsevä on vasta usean pelaajan keskiero:
  vasta kun |ero| > 2 x SE, malli on todennäköisesti systemaattisesti pielessä.
* Toteutuneita pisteitä ei syötetä suoraan ennusteeseen (ne perustuvat samoihin tilastoihin, jotka ovat jo mallin
  tahdeissa). Tulosten perusteella säädetään `SHRINK_MIN`, `CONV_K` ja `W_RATES` (config.py).

## Regressio vertaisryhmään

Pelaajan tahdit (laukaukset, syötöt, blokit, konversio) kutistetaan pienten otosten kohinan takia kohti keskiarvoa.
`USE_PEER_PRIORS = True` kutistaa kohti VERTAISRYHMÄN keskiarvoa (sama positio + sama jäähyaikataso tasakentällä/ylivoimalla,
rajat `TIER_CUTS`), ei kaikkien pelaajien keskiarvoa. Näin huippupelaaja ei regressoidu liian alas eikä syvyyspelaaja liian ylös.
Vertaisryhmän täytyy olla vähintään `PEER_MIN_POOL_MIN` painotettua minuuttia, muuten käytetään positiokeskiarvoa.
Kytke pois `USE_PEER_PRIORS = False`, jos haluat vanhan käytöksen. Vaikutus pitää arvioida omalla datalla.

## Kalibrointi oikealla datalla (calibrate_real.py)

`python calibrate_real.py --cache cache --config config.py` testaa, millä kausipainoilla (W_RATES) ja
kutistusvakioilla (SHRINK_MIN, CONV_K) malli ennustaa parhaiten. Kausi 2025 jaetaan satunnaisesti kahteen
osaan (esim. 15 % = "tämän kauden data", 85 % = ennustettava loppukausi), historiana kausi 2024.

Tulokset (lokakuu 2026, toistettu eri siemenillä):
- Painot 3.0/0.6/0.3 ylipainottivat alkukautta: 1.5/0.6/0.3 ja uudet kutistusvakiot pienensivät
  fantasiapisteiden ennustevirhettä 4–9 % kauden vaiheesta riippumatta, syöttöjen virhettä n. 14 %.
- Kalibrointikulmakerroin (1.0 = ennusteiden erot oikean kokoisia): tasakenttä ennen 0.94–0.99, ylivoima
  0.62–0.71 (erot liian suuria) -> uusilla asetuksilla kaikki 0.9–1.05.
- Syöttöjä kannattaa kutistaa selvästi enemmän kuin laukauksia (syötöt ovat paljon satunnaisempia).

## Ketjukaverit

Syöttötahti skaalataan Daily Faceoffin ketjun / puolustajaparin / ylivoimakentän mukaan:
`kerroin = (yksikön ympäristö / pelaajan oma ympäristö) ^ beta`, rajattu välille 0.8–1.25.
Ympäristö = kentällä syntyvät xG / 60 min ilman pelaajan omia laukauksia (MoneyPuck OnIce_F_xGoals − I_F_xGoals).
Beta mitattiin datasta: joukkuetta vaihtaneiden pelaajien syöttötahti muuttui ympäristön mukana
(tasakenttä: hyökkääjät ~0.6, puolustajat ~0.9), mutta maalien ja laukausten muutos oli lähellä nollaa, joten
kerroin koskee vain syöttöjä. DFO-ketju ennusti pelaajan todellisen ympäristön muutoksesta ~80 % (tasakenttä) ja
~70 % (ylivoima), ja beta on kerrottu tällä. Sarakkeet `mate_ES` ja `mate_PP` tulosteessa näyttävät kertoimen.
Pois päältä: `USE_LINEMATES = False`.

## Laukausyritykset, viime pelien jääaika ja bonusten hajonta (testattu lokakuussa 2026)

- **Laukaukset yrityksistä (käytössä):** laukausennuste = puoliksi suora laukaustahti, puoliksi
  laukausyritykset / 60 x pelaajan osuus maalia kohti (ylivoimalla 75 % yritysmallia). Kauden halkaisutesti:
  laukausennusteen virhe -5…-8 %, fantasiapisteet / 60 -1.6…-2.7 % (tasakenttä). Asetus `ATT_SOG`.
- **Viime pelien jääaika (EI käytössä):** NHL:n ottelukohtaisella datalla (kausi 2025-26) tuoreiden pelien
  painottaminen ei parantanut tasakenttä- eikä alivoima-ajan ennustetta lainkaan; ylivoima-ajassa virhe pieneni
  n. 3 sekuntia / ottelu, mikä on fantasiapisteinä merkityksetöntä. Daily Faceoffin rooli kattaa saman tiedon.
- **Pelaajakohtainen hajonta (EI käytössä):** pelaajan hajonnan toistettavuus kauden puoliskojen välillä oli
  0.00 (laukaukset), 0.00 (pisteet) ja -0.09 (blokit), eli eroja ei ole. Yleiset hajonnat tarkistettiin ensin
  2025-26-datalla (`BLK_R 6`, `PTS_R 12`) ja täsmennettiin 6.12.2026 seurannasta (31 iltaa): `SOG_R 30` (5+ laukauksen
  bonus 4,9 % -> 4,2 % vs toteuma 4,1 %), `SV_R 200`, `GA_R 100` sekä `GOALIE_PLAY_SHARE 0,965` (maalivahdin
  keskimääräinen peliosuus vaihtojen vuoksi).

## Vedonlyöntinäkymä (betting.py)

`.\run_betting.bat` (22.11.2026 alkaen; päivitetty 18.12.2026) ajaa mallin **koko liigan ajantasaisilla
NHL API -kokoonpanoilla** (`--players auto`, varalistana `players_monthly.csv`; oma `players_betting.csv` ohittaa
automaattihaun), joten mukana ovat kaikki illan otteluiden pelaajat — myös tuoreet nostot, siirrot ja syntymävuodet
(`birth_year`), ilman vanhentuneen kuukausilistan aiheuttamaa joukkuekohtaista vinoumaa. Tulokset kansioon
`output_bets\` (dailyn `output_daily\` ei muutu) ja `output_bets\betting.html`.
Jos PISTEKONE_REPO ja PISTEKONE_TOKEN on asetettu, luvut lähtevät sivulle (`publish.py --bets` -> `data/bets.json`), ja
Pistekone-sivun Vedonlyönti-osio käyttää niitä, kun päivä on sama kuin dailyn datassa. Ilman tätä ajoa osio näyttää
dailyn pelaajat. `run_betting.bat 2026-11-23` ajaa tietyn päivän.

**Jakaumien kalibrointi (28.11. & 18.12.2026):** 3+ / 4+ laukauksen vedot lasketaan negatiivisella binomijakaumalla
r = 30 sekä `betting.py`:ssä että Pistekone-sivulla (`pages/index.html`; seuranta 9 615 pelaajaottelua: 4+ ennuste
9,60 % vs toteuma 9,61 %). Piste (yli 0,5) käyttää Poissonia (`BET_PTS1_R = 1e6`, parempi LogLoss ja kalibrointi),
2+ pistettä `BET_PTS2_R = PTS_R` (12). config.py: `BET_SOG_R`, `BET_PTS1_R`, `BET_PTS2_R`.

**Pafin kertoimet, arvovedot ja vedonlyöntiseuranta (23.11. & 18.12.2026):** `run_betting.bat` hakee mallin ajon
jälkeen Pafin NHL-kertoimet (`paf_odds.py`, Kambin julkinen kerroinsyöte): piste (yli 0,5), 2+ pistettä, maali,
3+ ja 4+ laukausta sekä otteluvoittaja ja maalit yli/alle 5,5 ja 6,5, kaikki sisältäen jatkoajan. Päivän tilannekuva
arkistoidaan samalla kansioon `tracking/paf_YYYY-MM-DD.json` (ja ennuste `tracking/bets_expected_YYYY-MM-DD.csv`),
jolloin `python bet_track.py` laskee toteutuneen ROI:n ja kalibroinnin markkinoittain, EV-rajoittain ja rooliryhmittäin.
Kertoimet liitetään pelaajiin ottelun joukkueiden, syntymävuoden (`(YYYY)`, esim. Elias Pettersson 1998 vs 2004) ja
nimen perusteella sekä `publish.py --bets`:ssä että `betting.py --paf`:ssa (pelaajavedoissa näytetään vain
`avail >= 0,90`; oma `kertoimet.csv` korvaa Pafin kertoimet `betting.html`:ssa). Otteluvedoissa Pinnacle on
seurannassa (289 ottelua) mallin omaa ottelumallia tarkempi — vedonlyönti kannattaa keskittää pelaajavetoihin.
Sivun **Arvovedot**-taulukko listaa vedot, joissa mallin todennäköisyys × kerroin − 1 ylittää valitun rajan (oletus 5 %);
Paf-sarake on Pafin oma todennäköisyys katteen poiston jälkeen (kun vastaveto tarjolla), ja "iso ero" (> 10 %-yks.)
on useammin mallin kuin Pafin virhe. Näyttää:
- **Ottelut:** mallin maaliodottamat muodossa 3.12–2.71, voittotodennäköisyydet (sis. jatkoaika), jatkoajan
  todennäköisyys, yli 5.5 / 6.5 maalia (jatkoajan voittomaali mukana) ja reilut kertoimet. Jos Pinnaclen kertoimet
  olivat käytössä, rinnalla markkinan luvut ja mallin ero markkinaan.
- **Pelaajat:** vähintään 1 piste (yli 0.5), 2+ pistettä (yli 1.5), maali, 3+ ja 4+ laukausta – todennäköisyys ja
  reilu kerroin, olettaen että pelaaja pelaa.
- **Kertoimet vs. malli:** jos kansiossa on `kertoimet.csv` (sarakkeet pelaaja;markkina;kerroin, markkina =
  piste / 2pistetta / maali / 3laukausta / 4laukausta, otteluille esim. `ANA-VAN;koti;1,55` tai `ANA-VAN;yli6.5;2,10`),
  arvo = todennäköisyys x kerroin - 1.

Kalibrointi NHL:n pelikohtaisella datalla (2025-26): maalintekijä ja laukausrajat osuivat kokonaismäärissä n. ±1 %:iin;
piste / 2+ pistettä arvioitiin 2–6 % alakanttiin. Pinnacle on tarkka markkina: suuri ero siihen on useammin mallin virhe.

## Miten malli toimii

1. **Pelaajaprofiilit** (MoneyPuck, 3 kautta painotettuna 1.0 / 0.6 / 0.3): laukaukset, syötöt ja blokit per 60 min erikseen
   tasakentällä, ylivoimalla ja alivoimalla. Maalit = laukaukset × konversio; konversio kutistetaan pelaajan xG/laukaus-lukuun
   (skaalattuna pelipaikkaryhmän D/F todellisella G/xG-suhteella tasakentällä ja YV:llä, `CALIBRATE_XG_BY_POS = True`,
   lisätty 6.12.2026 korjaamaan MoneyPuckin puolustajien xG-aliarvio) ja siitä positioryhmän keskiarvoon. Pienet otokset
   (uudet pelaajat) regressoituvat keskiarvoon, joten kauden alku ei räjähdä.
2. **Roolit** (Daily Faceoff): 1.–4. ketju, 1.–3. puolustusyksikkö, ylivoima-/alivoimayksiköt ja vammat. Jäähyaika =
   roolin oletus (`config.py`, kalibroituna kauden mediaaniminuuteilla) sekoitettuna historiaan, ks. kohta "Jäähyajan ennuste";
   lisäksi DFO-listattujen hyökkääjien tasakenttätahdit huomioivat ketjukontekstin (`LINE_ES_MULT`, oletus L2 x1,05, L4 x0,94).
   Vammalistan (IR/out) pelaaja saa 0, DTD 0.28 (mitattu seurannasta 6.12.2026: 25,8 % pelasi), kokoonpanosta
   puuttuva 0.1 ja ylivoimaton 4. ketjun / 3. parin rotaatiopelaaja `DEPTH_AVAIL = 0.95` (seurannassa ~5 % alkulämmittely-/rotaatiopoissaolo).
3. **Joukkueluokitukset** (MoneyPuck `teams.csv`): hyökkäys (0.6 xGF + 0.4 GF) ja puolustus (xGA) suhteessa liigan keskiarvoon,
   kutistettuna 12 pelin "keskimääräisellä priorilla" + edellisten kausien painotus. Ottelun maaliodottamat =
   liigan keskiarvo × oma hyökkäys × vastustajan puolustus × kotietu (±4 %).
4. **Voittotodennäköisyys**: Poisson-maalimalli + tasapelikorjaus (~23 % otteluista jatkoajalle) + jatkoaika. Jos annat
   `--win-probs`, maalit jaetaan uudelleen niin, että voittotodennäköisyys täsmää annettuun lukuun.
5. **Pistelaskenta**: odotetut maalit, syötöt, alivoimabonus, laukaukset ja blokit ovat suoria odotusarvoja. Kynnysbonukset
   (5+ laukausta, 3+ blokkia, 3+ pistettä, hattutemppu, maalivahdin 35+ torjuntaa ja nollapeli) lasketaan jakaumien
   häntätodennäköisyyksinä (negatiivinen binomi / Poisson), ei pelkistä keskiarvoista.
6. **Maalivahdit**: aloitustodennäköisyys (DFO:n ennustettu aloittaja + kauden aloitusosuus) × [voitto 6p × P(voitto) +
   jatkoaikatappio 2p + päästetyt maalit −3.5p + torjunnat 0.7p + bonukset]. Odotetut päästetyt maalit =
   vastustajan maaliodottama × maalivahdin GA/xGA-suhde (kutistettu).

Pisteytys on `config.py`:n `SCORING`-sanakirjassa; jos pisteytys muuttuu, muuta vain sitä.

## Datalähteet ja käyttöehdot

* **MoneyPuck** – kausitason CSV:t (`skaters`, `goalies`, `teams`) ladataan heidän data-sivullaan listattuina tiedostoina
  (välimuisti 20 h). Data on ilmaista ei-kaupalliseen käyttöön, **lähde pitää mainita** (MoneyPuck.com).
  Sivu kieltää listaamattoman datan skreippauksen ilman lupaa, joten **päiväkohtaisia voittotodennäköisyyksiä ei haeta
  automaattisesti**. Vaihtoehdot: (a) kopioit päivän ennusteet `win_probs.csv`:ään käsin, (b) pyydät MoneyPuckilta luvan
  automaattiseen hakuun, tai (c) jätät tiedoston pois, jolloin malli käyttää omia joukkueluokituksiaan.
* **Evolving Hockey** – ei integroitu: sillä ei ole avointa rajapintaa, ja data vaatii kirjautumisen. MoneyPuckin `teams.csv`
  sisältää saman tiedon (xGF ja xGA erikseen; xGF% = xGF / (xGF + xGA)), ja malli käyttää sitä.
* **Daily Faceoff** – ketjut/ylivoima/vammat jäsennetään sivujen HTML:stä (1 sivu / s, välimuisti 3 h). Tarkista sivuston
  käyttöehdot omaan käyttöösi. Jos jäsennys epäonnistuu, malli jatkaa ilman kyseisen joukkueen rooleja.
* **NHL API** (`api-web.nhle.com`) – otteluohjelma.

## Mitä on testattu – ja mitä ei

Testattu (`python test_scoring.py`, `python test_pipeline.py`):
* Kaikki kaavat verrattu Monte Carlo -simulaatioon (miljoona ottelua): odotusarvot täsmäävät.
* Koko putki ja komentorivi synteettisellä MoneyPuck-tyylisellä datalla; nimien yhdistäminen; DFO-jäsennin testi-HTML:llä.
* Yksikkövirheiden suojaus (esim. `icetime` minuutteina pysäyttää ajon).

Kerroinmuunnos (`python test_odds.py`): marginaalin poisto, joukkuenimet, 2- ja 3-tiemarkkinat, aikavyöhyke ja tiedosto -> malli.

**Ei testattu oikealla datalla**: kehitysympäristössä ei ollut verkkoyhteyttä. The Odds API -kutsut ja vastauksen rakenne (perustuu dokumentaatioon), sarakenimet (MoneyPuck), NHL API:n
rakenne ja Daily Faceoffin HTML-rakenne perustuvat tietoon ja sivujen nykyiseen sisältöön. Aja siksi ensin
`python model.py --check-sources`, joka ilmoittaa puuttuvat sarakkeet ja jäsennysvirheet, ja katso ensimmäisen ajon
`diagnostiikka`-tulosteet (tunnistamattomat pelaajat, DFO-jäsennyksen laatu). Sarakkeet on lueteltu
`model.py`:n alussa (`SK_ALIASES`, `GL_ALIASES`, `TM_ALIASES`), joten korjaus on yhden rivin muutos.
Kehitysdatan luvut ovat keksittyjä; älä tulkitse testitulosteiden pistemääriä oikeiksi ennusteiksi.

## Tunnetut rajoitteet / jatkokehitys

* Mallia ei ole vielä kalibroitu toteutuneisiin fantasy-pisteisiin. Hyvä seuraava askel: tallenna `history/`-ennusteet,
  vertaa niitä toteumiin muutaman viikon ajan ja säädä dispersioparametrit (`SOG_R`, `PTS_R` jne.) ja kutistusvakiot.
* Loukkaantuneen pelaajan poissaolo ei siirrä muiden TOI:ta (kaskadia ei mallinneta); DFO:n päivitetyt ketjut hoitavat tämän
  sitä mukaa kun sivu päivittyy.
* DFO-sivut otetaan välimuistista vain, jos ne on haettu alle 10 min sitten (`DFO_CACHE_MIN` configissa, oletus 10).
  Aiemmin raja oli 3 h, jolloin illalla päivittyneet ketjut jäivät huomaamatta uusintaajossa.
* Ylivoimien määrää ei säädetä vastustajan jäähytaipumuksen mukaan; peräkkäisten pelipäivien vaikutus maalivahtien
  aloituksiin ei ole mukana – käytä `--overrides` vahvistetuille aloittajille ennen lukitusta.
* Pisteiden jakaumat oletetaan (negatiivinen binomi / Poisson); pelaajien välisiä korrelaatioita ei mallinneta, mikä
  ei vaikuta odotusarvoihin mutta vaikuttaisi, jos haluaisit simuloida koko kokoonpanon hajontaa.

## Tulosten katselu

`python show.py` tulostaa taulukon (pelaaja, joukkue, xPTS) suurimmasta pienimpään. Rajaukset: `--top 50`,
`--pos D` (C, W, F, D, G), `--club EDM`, `--max-price 7`, `--round 2`.

Lukemisen helpottamiseksi tuloksen voi kirjoittaa myös erilleen terminaalista:
* `--html` kirjoittaa sivun `output/top.html` ja avaa sen selaimessa (otsikoista järjestys, hakukenttä, palkit xPTS-sarakkeessa; `--no-open` ei avaa selainta)
* `--txt` kirjoittaa tekstitiedoston `output/top.txt` (avautuu VS Codessa)
* `--save lista.csv` tallentaa listan (puolipiste-erotin ja desimaalipilkku, avautuu suoraan suomalaiseen Exceliin)
* `--quiet` jättää terminaalitulostuksen pois

Esim. `python show.py --top 50 --html` tai `python show.py --pos F --max-price 7 --top 40 --html`.

## Päivittäinen ajo

Linux/macOS: katso `run_daily.sh` (cron-esimerkki tiedoston alussa). Windows: Tehtävien ajoitus (Task Scheduler) →
`python model.py --players players.csv` päivittäin. Suositus: aja aamulla ja uudelleen ennen kierroksen lukitusta, kun
aloittavat maalivahdit on vahvistettu.

## Pistekone-verkkosivu GitHub Pagesissa (publish.py)

Sivu `pages/index.html` on sama Pistekone kuin Clauden sivu, mutta se lukee illan luvut tiedostosta
`data/latest.json`. `publish.py` muuntaa `output_daily`-kansion tulokset tähän muotoon ja lähettää ne GitHubiin
GitHubin rajapinnan kautta, joten Gitiä ei tarvita. `run_dfs.bat` ajaa sen automaattisesti, kun asetukset on tehty.

Käyttöönotto (kerran):
1. github.com → **New repository** → nimi esim. `pistekone`, **Public**, rasti kohtaan *Add a README file* → Create.
2. Repositoriossa **Settings → Pages** → *Deploy from a branch* → Branch **main**, kansio **/ (root)** → Save.
3. Profiilikuva → **Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token**.
   Repository access: *Only select repositories* → `pistekone`. Permissions → Repository permissions →
   **Contents: Read and write**. Kopioi token.
4. PowerShell: `setx PISTEKONE_REPO "kayttajanimi/pistekone"` ja `setx PISTEKONE_TOKEN "token"`, sulje ja avaa uusi ikkuna.
5. `.\.venv\Scripts\python.exe publish.py --check` (tarkistus), sitten `.\.venv\Scripts\python.exe publish.py`.
6. Sivu: `https://kayttajanimi.github.io/pistekone/` (ensimmäinen julkaisu kestää 1–2 min).

Huom: julkinen repositorio = kuka tahansa linkin tietävä näkee sivun ja luvut (sivu pyytää hakukoneita olemaan
indeksoimatta sitä). Kun token vanhenee, luo uusi ja aja `setx PISTEKONE_TOKEN` uudelleen. `--dry-run` kirjoittaa vain `output_daily/latest.json`.

### Pilviajo suoraan Pistekoneen verkkosivulta (ilman VS Codea / kotikonetta)

Mallin (Daily Fantasy, Vedonlyönti ja Seuranta) voi ajaa suoraan selaimesta miltä tahansa laitteelta (läppäri reissussa,
pöytäkone tai puhelin) GitHub Actionsin kautta:

1. **Päivitä GitHubin fine-grained tokenin oikeudet** (`GitHub -> Settings -> Developer settings -> Personal access tokens -> Fine-grained tokens`, kohdistettuna `pistekone`-repositorioosi):
   - `Contents: Read and write`
   - `Actions: Read and write`
   - `Workflows: Read and write` *(tarvitaan työnkulkutiedoston `.github/workflows/pistekone.yml` vientiin)*
2. **(Valinnainen, suositus) Lisää Pinnaclen API-avain GitHubiin:**
   - Repositoriossa `Settings -> Secrets and variables -> Actions -> New repository secret` → nimi `ODDS_API_KEY` ja arvoksi oma The Odds API -avaimesi.
3. **Vie malli ja seurantahistoria kerran GitHubiin kotikoneelta:**
   - Tuplaklikkaa `sync_cloud.bat` (tai aja `python publish.py --sync-cloud`). Tämä lähettää Python-mallin, `tracking/`- ja `omistus/`-historian sekä `.github/workflows/pistekone.yml`-työnkulun yhtenä commitina GitHubiin.
4. **Käyttö selaimesta (läppäri / puhelin / kotikone):**
   - Avaa Pistekone-sivusi → **Data ja malli** → klikkaa **Ylläpitäjän pilviajo** ja tallenna GitHub-token kerran kyseiseen selaimeen (token pysyy vain oman selaimesi `localStorage`-muistissa eikä näy muille).
   - **Illan 1. Daily-ajo:** valitse Pafista ladattu `players_daily.csv`, syötä budjetti ja klikkaa **Aja Daily + Vedonlyönti** (tai **Aja vain Daily**).
   - **Illan uusinta-ajot lähellä lukitusta / pelkkä Vedonlyönti:** klikkaa suoraan **Aja Daily + Vedonlyönti**, **Aja vain Daily** tai **Aja vain Vedonlyönti** ilman tiedoston valitsemista — pilvi muistaa illan `players_daily.csv`:n ja budjetin (`cloud_daily.json`).
   - **Seuranta:** syötä edellisen kisan 5,75 € palkkaraja (`palkkaraja osallistujat voittaja`) ja liitä halutessasi Pafin omistuslista suoraan sivun tekstikenttään. Lisäksi GitHub Actions päivittää päättyneiden öiden NHL-toteumat automaattisesti joka aamu klo 11:15.

## NHL Monthly (daily-vaihdot): Kuukausikone (monthly.py, run_monthly.bat)

Turnaus 2.11.–6.12. (NHL:n päivämäärät; Suomen aikaa 2.–3.11. yöstä 6.–7.12. yöhön). Säännöt tiedostossa
`rules_monthly.json`: budjetti 103, enintään 3 pelaajaa / joukkue, 1 MV + 2 P + 6 H, kierros = NHL:n pelipäivä,
1 ilmainen vaihto / kierros (säästyy, enint. 32), yhteensä enintään 32 vaihtoa, 1 villi kortti.

Päivittäin ennen kierroksen takarajaa: `.\run_monthly.bat`. Se
1. ajaa mallin jokaiselle jäljellä olevalle ottelulle (`output_monthly\expected_points_per_game.csv`). Maalivahtien
   back-to-back on mukana: ykkösmaalivahti aloittaa 59 % B2B:n ensimmäisistä ja 34 % toisista otteluista
   (NHL 2024–26), muuten 69 % (`B2B_START_FACTOR` config.py:ssä; koskee myös dailya, kun eilinen ottelu tiedetään),
2. laskee **tarkan vaihtosuunnitelman** kokonaislukuoptimoinnilla (`monthly_exact.py`, HiGHS, oletus 120 s +
   vaihtoehdot; `--exact-time 0` = pois; aloitusjoukkueeseen kannattaa antaa enemmän aikaa, esim. `--exact-time 600`).
   **Villi kortti** on mukana: optimoija valitsee kortin kierroksen ja joukkueen samalla kuin muun suunnitelman
   (kortin kierroksella vaihdot eivät kuluta kiintiötä, säästetyt vaihdot nollautuvat, seuraavalla kierroksella taas
   1 vaihto). `--wc-from 2026-11-16` (tai rules_monthly.json: `"wildcard_from": "2026-11-16"`) sallii kortin vasta
   siitä kierroksesta alkaen; malli ei arvota kortin säästämistä yllätyksiä (loukkaantumisia) varten, joten
   myöhäinen kortti on varmempi valinta, kun pisteero on pieni. `--keep Wallstedt` (nimen osa, useampi pilkuilla)
   pitää pelaajan joukkueessa koko jakson, esim. pitkän aikavälin paras maalivahti. Joukkueesi päätellään edellisestä suunnitelmasta tai sivulta tallennetusta
   tiedostosta `kuukausikone_tila.json` (Lataukset-kansio tai mallikansio; myös tieto, onko villi kortti käytetty),
3. kirjoittaa `output_monthly\monthly.json` ja lähettää sen sekä sivun `pages\monthly.html` GitHub Pagesiin
   (`.../monthly.html`), jos PISTEKONE_REPO ja PISTEKONE_TOKEN on asetettu.

Sivu (Kuukausikone) näyttää aloitusjoukkueen, tämän kierroksen suosituksen (vaihda / säästä), vaihtoehdot ja koko jakson
suunnitelman. Jos oma joukkueesi poikkeaa suunnitelmasta, sivu laskee suunnitelman selaimessa (säde-haku + paikallishaku;
testissä noin 1 % tarkkaa optimointia heikompi). Pelaajalista: `players_monthly.csv` (hinnat pysyvät koko jakson).

## The Athleticin ennusteet pohjaennusteena (athletic.py)

Tiedosto `athletic_2026.csv` (The Athleticin Fantrax-projektiot, julkaistu 26.9.2026, ottelua kohden: TOI, G, A,
SOG, BLK) siirtää pelaajan **pohjaennusteen** (edellisten kausien osuus) Athleticin suuntaan. Tämän kauden data saa
edelleen normaalin painonsa, joten vaikutus pienenee kauden edetessä.

Testi (466 pelaajaa, kauden 2026-27 ensimmäiset ottelut): fantasypisteiden virhe 3.77 -> 3.33 (pelkkä Athletic) /
3.31 (80 % Athletic + 20 % malli); kun satunnaisvaihtelu vähennetään, korjattavissa oleva virhe pieneni noin 40 %.
Jääajan virhe 3.40 -> 2.86. Tulokkaat (alle 20 NHL-ottelua) ohitetaan, koska heillä Athletic ei ollut parempi.

Asetukset (config.py, oletukset): `USE_ATHLETIC = True`, `ATHLETIC_WEIGHT = 0.8`, `ATHLETIC_TOI_WEIGHT = 0.6`,
`ATHLETIC_MIN_GP = 20`. Tiedosto haetaan nimellä `athletic_<kauden aloitusvuosi>.csv` (tai .xlsx, välilehti
"Player Data"), joten ensi kaudella vanha tiedosto ei vaikuta.

Maalivahdit: Athleticin ennustamat ottelut (GP) sekoitetaan historiaan perustuvaan aloitusosuuteen painolla
`ATHLETIC_GOALIE_WEIGHT = 0.4` (testi 32 joukkuetta: paras paino 0.4, 90 % väli 0–0.75). Daily Faceoffin
maalivahtijärjestys ja vahvistetut aloittajat menevät edelleen edelle. Torjuntakykyä (SV%) ei käytetä: testissä
mallin oma GA/xGA-arvio ennusti kauden alkua hieman paremmin (paras Athletic-paino 0.1, väli 0–1).

## Käsin korjatut tiedot (overrides.csv)

Jos Daily Faceoffin loukkaantumistieto on vanhentunut (esim. maalivahti on jo palannut), tee mallikansioon
`overrides.csv`. `run_dfs.bat` ja `run_monthly.bat` käyttävät sitä automaattisesti, mutta vain sen päivän riveillä,
jotka vastaavat ajon päivämäärää (NHL:n päivä), joten vanha tiedosto ei jää vaikuttamaan:

    date,PlayerID,availability,p_start
    2026-10-28,4728325,,0.97

PlayerID löytyy pelaajatiedostosta. `availability` = kenttäpelaajan pelaamisen todennäköisyys, `p_start` =
maalivahdin aloitustodennäköisyys (tyhjä = ei muutosta). Daily Faceoffin vahvistettu aloittaja ohittaa myös
vanhentuneen loukkaantumismerkinnän, ja loukkaantuneen maalivahdin aloitukset siirtyvät joukkueen muille.

### Kokoonpanon säännöt (rules.json)

Dailyssa 1 maalivahti, 2–3 puolustajaa ja 5–6 hyökkääjää, yhteensä 9; hyökkääjistä 2–3 keskushyökkääjää ja
3–4 laitahyökkääjää. rules.json: `"slots": {"G": 1, "D": [2, 3], "F": [5, 6], "C": [2, 3], "W": [3, 4]}, "size": 9`.
`size` (pelaajia yhteensä) tarvitaan aina, kun pelipaikkamäärät ovat välejä. Optimointi ja Pistekone-sivu käyvät
läpi sekä 2 että 3 puolustajan kokoonpanot.

### Joukkueen maalit ja syötöt (TEAM_POINTS_NORMALIZE)

Pelaajien maali- ja syöttöodotukset skaalataan joukkueittain ja otteluittain niin, että listan pelaajien
odotetut maalit = 98 % joukkueen odotetuista maaleista (markkinaan sovitettu, jatkoaikamaali mukana) ja syötöt =
1,70 maalia kohden (NHL:n taso). Ennen tätä summa jäi keskimäärin noin 6 % alle ja syöttöjä tuli 1,6 / maali, joten
pisteiden todennäköisyydet olivat alakanttiin. Kerroin on rajattu 0,85–1,20. 18.12.2026 alkaen jos DFO-kokoonpanolla varustetun joukkueen aktiivisia
kenttäpelaajia on listalla alle 18 (`TEAM_FULL_SKATERS = 18.0`), tavoite skaalataan suhteessa aktiivisten määrään,
jotta puuttuvat pelaajat eivät paisuta muiden odotuksia. config.py: `TEAM_POINTS_NORMALIZE = False` kytkee pois;
`TEAM_GOAL_COVERAGE`, `TEAM_FULL_SKATERS`, `ASSISTS_PER_GOAL`, `TEAM_POINTS_CAP` säätävät.

### Maalivahdin vaihtosääntö (daily)

Dailyssa valittu maalivahti vaihtuu joukkuekaveriin, jos hän ei aloita. Siksi `run_dfs.bat` antaa maalivahdille
joukkueen maalivahtivuoron arvon: joukkueen maalivahtien `aloitustodennäköisyys x pisteet jos aloittaa` yhteensä.
Arvon saa joukkueen halvin maalivahti (tasahinnoilla todennäköisin aloittaja); joukkuekavereille jää oma arvo
(`e_pts_own`), koska heidän valitsemisensa ei toisi enempää. Kokoonpanossa näkyy "aloittaa 70 %, muuten vaihto".
Aloittajan varmistuminen muuttaa arvoa vain vähän, joten maalivahdin voi valita jo päivällä. Seurannassa
kokoonpanon toteuma lasketaan samalla säännöllä. Pois päältä: config.py:hyn `GOALIE_AUTO_SUB = False`.
Koskee vain dailyä (`--goalie-auto-sub`), ei kuukausikonetta. 6.12.2026: `apply_goalie_auto_sub` normalisoi
joukkueen maalivahtivuoron arvon `sum(p_start) = 1`:een, B2B-vähennys ei pudota aloittajaa ilman tervettä
kakkosvahtia, ja päiväajon B2B huomioidaan jo vastustajan maalivahtilaadussa (`gf_mix`).

### Kaksi dailyä samana päivänä (illan ja yön pelit)

Aja `run_dfs.bat` kummallekin erikseen, kummallakin kerralla sen dailyn oma `players_daily.csv`. Malli huomaa
itse, että pelaajalista kattaa vain osan päivän otteluista, ja nimeää erän ensimmäisen ottelun alkamisajan mukaan
(`ilta` = alkaa Suomen aikaa klo 12–23, `yo` = klo 0–11). Seuranta pitää erät erillään (`tracking\expected_<pvm>_ilta.csv`
ja `..._yo.csv`, omat kokoonpanot), ja seuraavana päivänä palkkarajat kysytään kummallekin erälle. Käsin:
`track.py cutline 2026-10-31 0.23 120.5 --slate yo`. output_daily\ ja Pistekone-sivu näyttävät viimeisimmän ajon.

**6 pelaajan daily** (esim. kahden ottelun ilta: 1 MV, 2 P, 1 KH, 2 LH): lisää komentoon `6p`, esim.
`run_dfs.bat 70 6p` tai `run_dfs.bat 70 3 6p`. Paras odotus, kisakokoonpanot, seuranta ja Pistekone-sivun optimoija
käyttävät silloin sääntöjä `rules_6.json` ja tasot (voittaja, palkkaraja) 6 pelaajan kisojen historiasta. Budjetti
annetaan aina komennolla. Jos illassa on vain kaksi ottelua ja 6p puuttuu, win.py muistuttaa siitä.

### Maalivahti ei pelaa omia kenttäpelaajia vastaan

Optimoija (paras odotus, myös Pistekone-sivu ja kisakokoonpanot) ei laita samaan kokoonpanoon maalivahtia ja
hänen vastustajansa kenttäpelaajia: niiden pisteet kumoavat toisiaan (vastustajan maali = maalivahdille miinusta).
Odotusarvossa sääntö maksaa yleensä vain kymmenyksiä, mutta kokoonpanon onnistumismahdollisuus turnauksessa kasvaa.
Pois päältä: config.py:hyn `AVOID_GOALIE_VS_OPP = False`, rules.json:iin `"avoid_goalie_vs_opp": false` tai
`optimize.py --allow-goalie-vs-opp`. Pistekone-sivulla valintaruutu "Ei omia pelaajia vastaan".

### Kokoonpanot kisoittain (win.py, sim.py)

`run_dfs.bat` simuloi illan 10 000 kertaa (sim.py): ottelut, maalintekijät, syöttäjät (ketju- ja YV-kaverit
saavat syötön todennäköisemmin), laukaukset, blokit ja maalivahdit samalla pisteytyksellä kuin malli. Simuloidut
keskiarvot vastaavat mallin odotuksia (tarkistus tulostuu). Ketju- ja YV-kavereiden yhteys on sovitettu seurannan
toteumiin (10.11.2026, 12 iltaa): syöttäjän paino x 8 saman ketjun hyökkääjällä, x 26 samalla YV-kentällä (YV-maali)
ja x 3,5 saman parin puolustajalla; hyökkääjää ja puolustajaa ei yhdistetä ketjun/parin numerolla (toteuma: ei
yhteyttä). Simuloidut korrelaatiot: sama ketju +0,31 (toteuma +0,30), sama ketju ja YV1 +0,47 (+0,50), hyökkääjä +
YV1-puolustaja +0,19 (+0,27). config.py: `SIM_ASSIST_FF` (7), `SIM_ASSIST_PP` (25), `SIM_ASSIST_DD` (2,5),
`SIM_ASSIST_FD` (0) = painon lisäys (paino = 1 + lisäys). Sen jälkeen win.py tekee kokoonpanot kisoittain.

**28.11.2026 uudelleensovitus (29 iltaa):** simulointi antoi muille joukkuekavereille (eri ketju / eri pari) liian
suuren korrelaation (+0,08 vs toteuma +0,03), koska noin puolet syötöistä meni maalintekijän kentällisen ulkopuolelle.
Nyt tasakenttämaalissa saman pelipaikan pelaajat muista ketjuista / pareista saavat syöttäjänä painon x 0,2 (vain kun
ketjut ja parit ovat tiedossa; ei ylivoimamaaleissa), ja painot ovat FF 2, DD 0,5, PP 25, FD 0. Korrelaatiot
(maalit + syötöt, toteuma / simulointi): sama ketju + sama YV +0,45 / +0,45, sama ketju eri YV +0,27 / +0,30,
hyökkääjä + puolustaja samassa YV:ssä +0,20 / +0,21, muuten +0,08 / +0,09, sama pari +0,15 / +0,10, muut +0,03 / +0,05.
Pinot (esim. kaksi eri ketjun hyökkääjää samasta joukkueesta) eivät enää saa liikaa yhteistä nousua.
config.py: `SIM_OTHER_SAMEPOS` (0,2; 1,0 = vanha tapa), `SIM_PACE_K` (40) ja yllä olevat `SIM_ASSIST_*`.
**6.12.2026 simulaatiokorjaus:** syöttäjäpainoille tehdään joukkuekohtainen marginaalitasapainotus ennen arvontaa,
jotta ketju-/YV-korrelaatiot ja `OTHER_SAMEPOS`-kerroin eivät siirrä syöttöjä hyökkääjiltä puolustajille; mukana
myös alivoima-/rl-pisteet sekä maalivahtien peliosuus (`GOALIE_PLAY_SHARE 0,965`).

**22.11.2026 alkaen vain 5,75 € (päivitetty 19.12.2026):** Pistekone ehdottaa kolme 5,75 €:n kokoonpanoa: **paras odotus** (mallin suurin
odotettu pistemäärä, `config.B_FIRST_OPT = True`), **palkat** (ylittää palkkarajan useimmin, enintään 6 samaa pelaajaa
`B_CASH_MAX_SHARED = 6` ja eri maalivahti kuin paras odotus) ja **voitto** (nostaa eniten todennäköisyyttä, että vähintään yksi kolmesta yltää
voittajan tasolle, painottaen samalla vähemmän omistettuja pinoja kenttää vastaan `B_WIN_OWN_WEIGHT = 0.12`). 0,23 €:n kokoonpanot lasketaan yhä sisäisesti 5,75 €:n ehdokkaiksi, mutta niitä ei näytetä
(`config.DAILY_023 = True` tai `win.py --with-023` palauttaa ne). Testi 23 kierroksella (22.11.2026, Pafin
palkintotaulukko): paras odotus + palkat + voitto ja vanha palkat 1 + palkat 2 + voitto antoivat saman odotetun tuoton
(+279 €), paras odotus + 2 voittoon ja palkat + 2 voittoon noin 13 € vähemmän. Alla vanha kuvaus molemmista kisoista.

* **0,23 €** (palkinnot kärjessä): kolme kokoonpanoa (`config.WIN_ENTRIES = 3`, tai `win.py --entries 1`), jotka
  yhdessä yltävät voittajan tasolle mahdollisimman usein. Ensimmäinen yltää yksinään useimmin; toinen ja kolmas
  valitaan sen mukaan, paljonko ne nostavat todennäköisyyttä, että VÄHINTÄÄN YKSI osuu, joten ne onnistuvat eri
  iltoina (eri ketjut ja ottelut) eivätkä toista ensimmäistä.
* **5,75 €**: kolme kokoonpanoa.
  * Kaksi palkkarajalle (`config.B_CASH_ENTRIES = 2`, tai `win.py --b-cash 1`). Kumpikin valitaan oman
    todennäköisyytensä mukaan, joten odotettu palkkasijojen määrä pysyy suurena. Toinen saa jakaa ensimmäisen
    kanssa enintään 6 pelaajaa (`config.B_CASH_MAX_SHARED = 6`), jotta runko pysyy vahvana mutta yksi huono ottelu ei kaada molempia.
    Jos tällaista kokoonpanoa ei löydy, raja löysenee pelaaja kerrallaan.
  * Yksi 5,75 €:n voittajan tasolle (`config.B_WIN_ENTRIES = 1`, tai `win.py --b-win 0`). Se valitaan niin, että
    vähintään yksi kisan kolmesta kokoonpanosta yltää voittajan tasolle mahdollisimman usein, hyödyntäen `ownpred.py`:n
    omistusennustetta (`config.B_WIN_OWN_WEIGHT = 0.12`, 0 = pois).
  * Palkat 2 ja voitto eivät käytä aiempien 5,75 €:n kokoonpanojen maalivahteja (`config.B_DIVERSIFY_GOALIE = True`,
    6.12.2026 alkaen kaikki kolme 5,75 €:n kokoonpanoa saavat eri maalivahdin kun ehdokkaita on), jotta yksi
    maalivahdin huono ilta ei kaada useampaa kokoonpanoa. `p_any_cash_b` kattaa kaikki kolme 5,75 €:n kokoonpanoa.
    0,23 €:n kokoonpanoja ei rajoiteta.
  * Ilman näitä asetuksia configissa käytetään oletuksia 2, 1 ja 6.

Tasot (levels.py) = voittajan pisteet ja palkkaraja suhteessa **illan kattoon**: paras jälkikäteen mahdollinen
kokoonpano ilman budjettia ja joukkuerajaa. Katto lasketaan jokaiselle kirjatulle illalle omistuslistan Pafin
tuloksista (omistus\-kansio; kokoonpanon koko päätellään omistusprosenteista, kahden ottelun illan 6 pelaajan kisat
erikseen) tai, jos listaa ei ole, NHL:n tilastoista (tracking\ceilings.csv). Suhde arvioidaan kaikista saman
kokoonpanokoon illoista ja sovitetaan illan otteluiden määrään (isona iltana katto kasvaa enemmän kuin voittajan
pisteet). Simuloinnissa jokaiselle simuloidulle illalle lasketaan sama katto, ja taso = suhde x katto. Taulukko ja
suhteet: `python levels.py`. Jos iltoja on alle 5, käytetään suhdetta mallin parhaaseen odotukseen. Ehdokkaat laitetaan järjestykseen,
valitaan ja raportoidaan kolmella erillisellä simulaatio-otoksella, joten sattuma ei näytä paremmalta kuin on;
jos mikään ei voita parasta odotusta, valitaan paras odotus. Tulostuu taulukko: odotus, paras 10 %, 0,23 €
voittajan taso ja palkkaraja, 5,75 € voittajan taso ja palkkaraja sekä todennäköisyydet, että vähintään yksi kisan
kokoonpanoista osuu. Tallentuu `output_daily\voittokokoonpano.csv` (kaikki kokoonpanot), `output_daily\voitto.json`
(Pistekone-sivun painikkeet 0,23 € · 1/3 … ja 5,75 € · palkat 1/2 ja 5,75 € · voitto) ja `tracking\win_lineups.csv`
(sarake key: a1–a3 = 0,23 €, b ja b2 = 5,75 €:n palkkarajalle, bw = 5,75 €:n voittoon;
seurannassa toteumat ja palkkarajavertailu kisan omaa kokoonpanoa vastaan).

### Omistusennuste (ownpred.py)

`run_dfs.bat` ennustaa ennen kisakokoonpanojen valintaa, kuinka suuri osa kentästä valitsee kunkin pelaajan (0,23 € ja
5,75 € kisat). Opetusdata on aiempien iltojen omistuslistat (omistus\-kansio, ml. Pafin etukirjaintunnisteiden siivous
kuten `"Jack J. Hughes"`) yhdistettynä saman illan ja erän mallin xPTS:ään; malli käyttää hintaa, xPTS:ää, xPTS/hintaa
ja niiden järjestystä pelipaikan sisällä. Ennuste näkyy Pistekone-sivulla (sarake Omistus* ja kokoonpanon omistus
yhteensä), tallentuu `output_daily\omistusennuste.csv`:hen ja `tracking\ownpred_<pvm>.csv`:hen, ja `win.py`:n
voittokokoonpano (`bw`) hyödyntää sitä suosiakseen tasavahvoista korkean katon pinoista vähemmän omistettua. Seuranta
vertaa ennustetta toteutuneeseen, kun illan omistuslista on tallennettu (Seuranta, Omistusennusteen osuvuus). Osuvuus ja
takautuva testi: `python ownpred.py --check`.

Samalla seuranta vertaa, kuinka hyvin mallin xPTS, Pafin hinta ja niiden yhdistelmä ennustavat Pafin toteutuneita
pisteitä (`python ownpred.py --check`). 41 illan aineistossa (9 617 pelaajailtaa) mallin xPTS (`R² = 0,167`) voitti
Pafin hinnan (`0,140`) selvästi eikä yhdistelmä (`0,169`) tuonut lisähyötyä, joten hintaa ei sekoiteta pisteodottamaan.

### Kertoimettomien otteluiden joukkue-erot (markkinaan kalibroitu)

Kertoimet ovat saatavilla vain 1-2 päivää etukäteen; kauempana (kuukausikone) malli käyttää omia joukkuearvioitaan,
joiden erot ovat olleet markkinaa suurempia. Jokainen ajo tallentaa kertoimelliset ottelut
(`tracking\market_vs_model.csv`: markkinan ja mallin odotetut maalit), ja malli arvioi niistä kertoimen k
(markkinan ero ~ k x mallin ero, ero = log(kotimaalit / vierasmaalit); ennakkoarvo 0,9 painolla 20 ottelua, rajat
0,5-1,0). Kertoimettomissa otteluissa joukkue-ero kerrotaan k:lla, maalien kokonaismäärä säilyy. Ajo tulostaa
käytetyn kertoimen. config.py: `SPREAD_SHRINK = 1.0` = pois, luku = kiinteä kerroin, "auto" (oletus) = datasta;
`SPREAD_SHRINK_PRIOR`, `SPREAD_SHRINK_N0`.

### Syöttöjen kalibrointi (seurannasta)

Seurannassa (10.11.2026, 12 iltaa) syöttöennusteet olivat liian tasaisia: toteutuneet syöttöpisteet ≈ 1,37 x mallin
ero keskiarvosta (95 % väli 1,20-1,53), kun maalit, laukaukset ja blokit osuivat (kerroin noin 1,0-1,1). Tähdet
jäivät syötöistä noin 0,5 pistettä / ottelu alle, syvyyspelaajat hieman yli. Malli venyttää nyt jokaisen pelaajan
syöttötahtia illan keskiarvosta: x' = m + k (x - m), ja joukkueen syöttösumma normalisoidaan sen jälkeen kuten ennen.
k arvioidaan `tracking\log.csv`:stä (kalibroimaton ennuste sarakkeessa pts_assists_raw) ja vedetään kohti 1:tä:
k = 1 + (b - 1) x illat / (illat + 6), rajat 1,0-1,5 (12 illalla k ≈ 1,25). Koskee dailyä, simulointia,
kisakokoonpanoja, vedonlyöntiä ja kuukausikonetta. Ajo tulostaa käytetyn kertoimen. config.py: `ASSIST_STRETCH`
("auto" oletus, luku = kiinteä, 1.0 = pois), `ASSIST_STRETCH_N0`, `ASSIST_STRETCH_CLIP`.
28.11.2026 (28 iltaa) mitattu kulmakerroin oli 1,20 ja käytetty k 1,16; jäännösvirheen kulmakerroin 1,04.
6.12.2026: venytys tehdään erikseen hyökkääjien ja puolustajien omasta keskiarvosta, jotta se ei paina halpoja
puolustajia alas.

### Puolustajien kalibrointi (seurannasta)

Seurannassa (28.11.2026, 28 iltaa, välit illoittain klusteroitu) puolustajien fantasiapisteet olivat +0,33 ±0,30
pistettä / pelattu ottelu mallia suuremmat: maalit +18 % ja syötöt +11 %, laukaukset ja blokit osuivat. Hyökkääjillä
ei vastaavaa eroa (keskushyökkääjät +0,10, laitahyökkääjät -0,08), eikä koko liigan maalitasossa (jatkoajan maalit
mukaan lukien Pinnacle 6,27, malli 6,26, toteuma 6,30 maalia / ottelu). Malli kertoo nyt puolustajien maali- ja
syöttöodotukset kertoimilla, jotka lasketaan `tracking\log.csv`:stä (toteuma / ennuste ennen tätä kalibrointia,
sarakkeet def_kg / def_ka) ja vedetään kohti 1:tä: k = 1 + (suhde - 1) x illat / (illat + 6), rajat 1,0-1,3.
28.11.: maalit x1,15, syötöt x1,09 (puolustajat keskimäärin +0,2 pistettä, kärkipuolustajat +0,5-0,8). Kerroin
tehdään joukkueen maali-/syöttösumman normalisoinnin jälkeen, joten hyökkääjien odotukset eivät muutu. Koskee
dailyä, simulointia, vedonlyöntiä ja kuukausikonetta; ajo tulostaa kertoimet. config.py: `DEF_CALIB` ("auto"
oletus, luku tai (maalit, syötöt) = kiinteä, 1.0 = pois), `DEF_CALIB_N0`, `DEF_CALIB_CLIP`.
**6.12. & 19.12.2026 juurisyykorjaus:** Aliarvion kaksi syytä (MoneyPuckin xG-vinouma puolustajilla sekä yhteisestä keskiarvosta
tehty syöttövenytys) korjattiin suoraan profiileissa (`CALIBRATE_XG_BY_POS`) ja `apply_assist_stretch`:ssä, minkä jälkeen
puolustajien seuranta osui kohdalleen (6,19 vs 6,24 p). Siksi `DEF_CALIB` on nyt oletuksena `1.0` (pois), ja `"auto"`-tilassa
rajat ovat symmetriset `DEF_CALIB_CLIP = (0.85, 1.30)` yksisuuntaisen kohinaräikän estämiseksi.

## Mallin tarkkuuden seuranta (track.py)

`run_dfs.bat` tallentaa joka illan ennusteet (`tracking\expected_<pvm>.csv` + mallin paras kokoonpano) ja seuraavana
päivänä hakee NHL:n viralliset ottelutilastot (api.nhle.com) ja laskee toteutuneet fantasypisteet täsmälleen samalla
pisteytyksellä: maalit, syötöt, alivoimapisteet, laukaukset, blokit, VL-maalit ja kaikki kynnysbonukset;
maalivahdeille voitto, jatkoaikatappio (sis. VL-tappiot), päästetyt (ei tyhjiin maaleihin päästettyjä), torjunnat,
35+ torjuntaa ja nollapeli (vain koko ottelun pelanneelle, NHL:n tilaston mukaan). Yhteenveto tulostuu ajon alussa:
harha pelipaikoittain, kalibrointi, komponentit, pelaamisen ennuste, maalivahdit ja mallin kokoonpanon toteuma.

    python track.py report                     # yhteenveto
    python track.py actual 2026-10-28          # yhden illan toteutuneet pisteet
    python track.py cutline 2026-10-29 0.23 138.5 --entries 246 --winner 182.2   # palkkaraja käsin / korjaus

Palkkarajat: `run_dfs.bat` kysyy ajon alussa edellisen ajetun illan 5,75 €:n dailyn tulokset (0,23 € lopetettiin 22.11.2026), jos niitä ei ole
vielä tallennettu. Kirjoita `palkkaraja osallistujat voittaja`, esim. `138,5 246 182,2` (pelkkä palkkaraja riittää,
Enter ohittaa). Saman illan ja kisan uusi syöttö korvaa vanhan rivin. Kisat voi vaihtaa config.py:ssä:
`CONTESTS = (5.75,)` (oletus) tai `CONTESTS = (0.23, 5.75)`. Scout Gamingin palvelin ei anna tuloksia muille kuin Pafin omalle sivulle, joten
haku ei ole automaattinen.

Pelaajat yhdistetään NHL:n tunnuksella (`nhl_id` ennustetiedostossa); vanhemmissa tiedostoissa nimellä ja joukkueella.

Yhteenveto näkyy myös Pistekoneen **Seuranta**-välilehdellä: GitHub-sivulle se päivittyy `run_dfs.bat`-ajon mukana
(`data/tracking.json`), Clauden sivulle valitsemalla `output_daily\seuranta.json` muiden tiedostojen kanssa.

### Omistusprosentit (leikepöydältä)

`run_dfs.bat` kysyy palkkarajojen jälkeen eilisen kisojen omistuslistat: kopioi Pafin kisan pelaajalista
(Ctrl+A, Ctrl+C) ja paina Enter (o + Enter = ohita). Lista tarkistetaan (pelaajat tunnistetaan, omistukset yhteensä
noin 900 %) ja tallennetaan nimellä `omistus\PÄIVÄ[_erä]_KISA.txt`, esim. `omistus\2026-10-31_ilta_023.txt`.
Kaikki listat kootaan tiedostoon `tracking\ownership.csv`. Käsin: `track.py ownership 2026-10-31 0.23 [--slate ilta]`
(leikepöydältä) tai `track.py ownership` (kokoaa kansion listat). Pois: config.py `ASK_OWNERSHIP = False`.

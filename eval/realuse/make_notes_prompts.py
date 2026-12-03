#!/usr/bin/env python3
"""The notes -> message case: the model gets a person's own rough notes and an instruction.

This is how the fence email was written: the owner's facts, questions and order, turned
into sentences by Claude in simple German. Almost none of the model's own style survives,
which is why every round so far scored it as human. Notes are terse fragments in the
language of the message, as a person would jot them, with specifics and the odd typo.
Test-only, like prompts.jsonl.

    python eval/realuse/make_notes_prompts.py > eval/realuse/notes_prompts.jsonl
"""
import itertools
import json

NOTES = {
    "followup": {
        "en": "Mr Hale - want to give order quickly. last qs: photo of bin shed? front door same style as fence? motor: AVO ok, can u fit shelly plus uni or i bring it? rubble - can u take it, else we get skip, then drop that line. how does planning work after order? contact for paving pls, driveway same time = one skip. call me 0151 2233 4411",
        "de": "Hr. Maurer - wollen schnell beauftragen. letzte fragen: foto vom mülltonnenhäuschen? tür vorne im selben stil wie zaun? antrieb AVO passt, shelly plus uni einbauen oder bring ich mit? bauschutt mitnehmen? sonst container, dann position raus. wie läuft planung nach bestellung? kontakt pflasterer bitte, einfahrt gleichzeitig = ein container. tel 0151 2233 4411",
        "es": "Sr. Ortega - queremos encargar rápido. últimas preguntas: foto del cuarto de basuras? puerta delantera mismo estilo que la valla? motor AVO ok, pueden poner shelly plus uni o lo llevo yo? escombros se los llevan? si no ponemos contenedor y quitamos esa partida. cómo va la planificación tras el pedido? contacto del que hace el pavimento, entrada a la vez = un contenedor. tel 612 334 411",
        "fr": "M. Girard - on veut commander vite. dernières questions : photo du cache-poubelles ? portillon devant même style que la clôture ? motorisation AVO ok, vous posez un shelly plus uni ou je le fournis ? gravats vous les reprenez ? sinon benne et on enlève la ligne. comment se passe la planif après commande ? contact pour le pavage svp, allée en même temps = une seule benne. tél 06 12 33 44 11",
        "it": "Sig. Fontana - vogliamo ordinare presto. ultime domande: foto del copribidoni? cancelletto davanti stesso stile della recinzione? motore AVO ok, montate voi uno shelly plus uni o lo porto io? macerie le portate via? altrimenti cassone e togliamo la voce. come funziona la progettazione dopo l'ordine? contatto per la pavimentazione, vialetto insieme = un cassone. tel 333 122 4411",
        "nl": "Dhr. Visser - willen snel opdracht geven. laatste vragen: foto van kliko-ombouw? poortje voor in zelfde stijl als hek? motor AVO prima, shelly plus uni inbouwen of neem ik mee? puin meenemen? anders container, dan post eruit. hoe gaat planning na bestelling? contact bestrating graag, oprit tegelijk = één container. tel 06 1233 4411",
        "pl": "Pan Nowak - chcemy szybko zlecić. ostatnie pytania: zdjęcie wiaty na śmietniki? furtka z przodu w tym samym stylu co płot? napęd AVO ok, zamontujecie shelly plus uni czy ja przywiozę? gruz zabierzecie? jak nie to kontener i wtedy pozycja wypada. jak wygląda planowanie po zamówieniu? kontakt do brukarza prosze, podjazd w tym samym czasie = jeden kontener. tel 601 233 441",
        "pt": "Sr. Almeida - queremos encomendar rápido. últimas perguntas: foto do abrigo dos caixotes? portão da frente no mesmo estilo da vedação? motor AVO ok, montam um shelly plus uni ou levo eu? entulho levam? senão contentor e tiramos essa linha. como funciona o planeamento depois da encomenda? contacto do calceteiro pf, entrada ao mesmo tempo = um contentor. tel 912 334 411",
        "tr": "Ahmet bey - siparişi hızlı vermek istiyoruz. son sorular: çöp kutusu kabininin fotosu var mı? ön kapı çitle aynı tarzda olabilir mi? motor AVO olur, shelly plus uni takar mısınız yoksa ben mi getireyim? moloz alır mısınız? yoksa konteyner koyarız, o kalem çıkar. sipariş sonrası planlama nasıl? parke taşı için iletişim lütfen, garaj yolu aynı anda = tek konteyner. tel 0532 233 4411",
    },
    "doctor": {
        "en": "dr surgery - appt thu 14:30 for my son (Leo, 7) need to move, school trip. any slot next week after 3? also repeat prescription for his inhaler still needed, pharmacy says no new one came. reply by email fine",
        "de": "praxis dr. kern - termin do 14:30 für meinen sohn (leo, 7) muss verschoben werden, klassenfahrt. nächste woche nach 15 uhr was frei? außerdem folgerezept fürs spray, apotheke sagt nichts angekommen. antwort per mail ok",
        "es": "consulta dra. ruiz - cita jueves 14:30 de mi hijo (leo, 7) hay que cambiarla, excursión del cole. algo la semana que viene después de las 15? además receta del inhalador, la farmacia dice que no ha llegado. respuesta por mail vale",
        "fr": "cabinet dr martin - rdv jeudi 14h30 pour mon fils (léo, 7 ans) à déplacer, sortie scolaire. un créneau semaine pro après 15h ? aussi renouvellement ordonnance ventoline, la pharmacie a rien reçu. réponse par mail ok",
        "it": "studio dott. ricci - visita gio 14:30 per mio figlio (leo, 7) da spostare, gita scolastica. qualcosa la prossima settimana dopo le 15? poi ricetta per lo spray, la farmacia dice che non è arrivata. risposta per mail va bene",
        "nl": "huisarts dr. de vries - afspraak do 14:30 voor mijn zoon (leo, 7) moet verzet, schoolreisje. volgende week iets na 15u? ook herhaalrecept puffer, apotheek zegt niks binnen. antwoord per mail prima",
        "pl": "przychodnia dr kowalska - wizyta czw 14:30 syna (leo, 7 lat) trzeba przełożyć, wycieczka szkolna. coś w przyszłym tyg po 15? i recepta na inhalator, apteka mówi że nie doszła. odpowiedź mailem ok",
        "pt": "consultório dra. costa - consulta qui 14:30 do meu filho (leo, 7) tem de mudar, visita de estudo. alguma vaga pra semana depois das 15? e receita da bomba, farmácia diz que não chegou. resposta por mail ok",
        "tr": "dr. yılmaz muayenehanesi - oğlumun (leo, 7) perşembe 14:30 randevusu değişmeli, okul gezisi. haftaya 15ten sonra boşluk var mı? bir de inhaler reçetesi, eczane gelmedi diyor. mail ile cevap olur",
    },
    "garage": {
        "en": "garage - golf 2017, service done tues, since then warning light oil + rattling at cold start. invoice says oil changed. can i bring it back fri morning? need car sat for wedding. if not fixable courtesy car?",
        "de": "werkstatt - golf bj 2017, inspektion di gemacht, seitdem öl-warnlampe + klappern beim kaltstart. rechnung sagt öl gewechselt. kann ich fr früh vorbeikommen? brauche auto sa für hochzeit. wenn nicht machbar leihwagen?",
        "es": "taller - golf 2017, revisión el martes, desde entonces testigo de aceite + ruido al arrancar en frío. en la factura pone cambio de aceite. puedo llevarlo el viernes por la mañana? necesito el coche el sábado, boda. si no se puede coche de sustitución?",
        "fr": "garage - golf 2017, révision faite mardi, depuis voyant huile + claquement au démarrage à froid. facture dit vidange faite. je peux passer ven matin ? besoin de la voiture sam pour un mariage. sinon véhicule de prêt ?",
        "it": "officina - golf 2017, tagliando fatto mar, da allora spia olio + rumore all'avvio a freddo. in fattura c'è cambio olio. posso portarla ven mattina? mi serve sab per un matrimonio. se no auto sostitutiva?",
        "nl": "garage - golf 2017, onderhoud di gedaan, sindsdien olielampje + geratel bij koude start. factuur zegt olie ververst. kan ik vr ochtend langskomen? auto nodig za voor bruiloft. zo niet leenauto?",
        "pl": "warsztat - golf 2017, przegląd we wt, od tego czasu kontrolka oleju + stukanie przy zimnym starcie. na fakturze wymiana oleju. moge przyjechać w pt rano? auto potrzebne w sob na wesele. jak się nie da to zastępcze?",
        "pt": "oficina - golf 2017, revisão feita terça, desde aí luz do óleo + barulho no arranque a frio. fatura diz mudança de óleo. posso levar sexta de manhã? preciso do carro sábado, casamento. se não der carro de substituição?",
        "tr": "servis - golf 2017, salı bakım yapıldı, o zamandan beri yağ lambası + soğuk çalıştırmada takırtı. faturada yağ değişti yazıyor. cuma sabah getirebilir miyim? cumartesi düğün var araba lazım. olmazsa ikame araç?",
    },
    "rental": {
        "en": "host of the flat in porto - arrive sat around 23:00 not 16:00, flight moved. key box code? parking near? we're 2 adults 1 baby, travel cot available? thanks, checkout sun ok as booked",
        "de": "vermieter ferienwohnung porto - ankunft sa ca 23 uhr statt 16, flug verschoben. code schlüsselbox? parken in der nähe? wir sind 2 erw + 1 baby, reisebett da? danke, abreise so wie gebucht",
        "es": "anfitrión piso oporto - llegamos sáb sobre las 23 no a las 16, cambiaron el vuelo. código de la caja de llaves? aparcamiento cerca? somos 2 adultos y un bebé, hay cuna de viaje? gracias, salida dom como reservado",
        "fr": "hôte appart porto - arrivée sam vers 23h au lieu de 16h, vol décalé. code boîte à clés ? parking à côté ? on est 2 adultes + 1 bébé, lit parapluie dispo ? merci, départ dim comme prévu",
        "it": "host appartamento porto - arriviamo sab verso le 23 non alle 16, volo spostato. codice cassetta chiavi? parcheggio vicino? siamo 2 adulti + 1 neonato, c'è un lettino da viaggio? grazie, partenza dom come da prenotazione",
        "nl": "verhuurder appartement porto - aankomst za rond 23u ipv 16u, vlucht verzet. code sleutelkastje? parkeren in de buurt? we zijn 2 volw + 1 baby, campingbedje aanwezig? dank, vertrek zo zoals geboekt",
        "pl": "gospodarz mieszkania w porto - przyjazd w sob ok 23 a nie 16, lot przesunięty. kod do skrytki na klucze? parking blisko? 2 dorosłych + niemowlę, jest łóżeczko turystyczne? dzięki, wyjazd w nd jak w rezerwacji",
        "pt": "anfitrião do apartamento no porto - chegamos sáb por volta das 23h e não 16h, voo mudou. código da caixa das chaves? estacionamento perto? somos 2 adultos + 1 bebé, há berço de viagem? obrigado, saída dom como reservado",
        "tr": "porto daire ev sahibi - cumartesi 16 yerine 23 gibi varıyoruz, uçuş değişti. anahtar kutusu şifresi? yakında park yeri? 2 yetişkin 1 bebeğiz, portatif bebek yatağı var mı? teşekkürler, pazar çıkış rezervasyondaki gibi",
    },
    "boss": {
        "en": "to Sarah - need fri 12th off, moving flat. report for Meyer done by thu, Tom knows the open points. on phone in emergency. ok?",
        "de": "an sarah - brauche fr den 12. frei, umzug. bericht für meyer bis do fertig, tom kennt die offenen punkte. im notfall telefonisch erreichbar. ok?",
        "es": "a sara - necesito libre el vie 12, mudanza. informe de meyer listo el jue, tomás sabe lo que queda pendiente. para urgencias por teléfono. vale?",
        "fr": "à sarah - besoin de poser ven 12, déménagement. rapport meyer fini jeudi, thomas connaît les points ouverts. joignable par tél en cas d'urgence. ok ?",
        "it": "a sara - mi serve libero ven 12, trasloco. report per meyer pronto gio, tommaso sa i punti aperti. reperibile al telefono per urgenze. ok?",
        "nl": "aan sarah - vr de 12e vrij nodig, verhuizing. rapport meyer do af, tom weet de open punten. in noodgeval telefonisch bereikbaar. ok?",
        "pl": "do sary - potrzebuje wolne pt 12, przeprowadzka. raport dla meyera gotowy w czw, tomek zna otwarte punkty. w razie czego pod telefonem. ok?",
        "pt": "para a sara - preciso de folga sex dia 12, mudança de casa. relatório do meyer pronto qui, o tomás sabe os pontos em aberto. contactável por telefone em urgência. ok?",
        "tr": "sare'ye - 12si cuma izin lazım, taşınıyorum. meyer raporu perşembe hazır, tom açık konuları biliyor. acil durumda telefonla ulaşılabilirim. olur mu?",
    },
    "club": {
        "en": "to all parents u11 team - training moved to wed 17:30 from next week, pitch 2. away game sat 9:00 in riverside, meet 8:15 at club, need 3 drivers. kit wash rota: this week the Browns. pls reply if you can drive",
        "de": "an alle eltern u11 - training ab nächster woche mi 17:30, platz 2. auswärtsspiel sa 9 uhr in waldheim, treffpunkt 8:15 am verein, brauchen 3 fahrer. trikotwäsche diese woche familie braun. bitte melden wer fahren kann",
        "es": "a todos los padres del alevín - entreno pasa al miércoles 17:30 desde la semana que viene, campo 2. partido fuera sáb 9:00 en villanueva, quedamos 8:15 en el club, hacen falta 3 conductores. lavar equipaciones esta semana familia gómez. decid quién puede llevar",
        "fr": "à tous les parents u11 - entraînement déplacé au mer 17h30 à partir de la semaine pro, terrain 2. match à l'extérieur sam 9h à villeneuve, rdv 8h15 au club, besoin de 3 chauffeurs. lavage maillots cette semaine famille bernard. répondez si vous pouvez conduire",
        "it": "a tutti i genitori under 11 - allenamento spostato a mer 17:30 dalla prossima settimana, campo 2. trasferta sab ore 9 a villanova, ritrovo 8:15 al campo, servono 3 autisti. lavaggio maglie questa settimana famiglia colombo. scrivete chi può guidare",
        "nl": "aan alle ouders o11 - training vanaf volgende week wo 17:30, veld 2. uitwedstrijd za 9u in nieuwdorp, verzamelen 8:15 bij de club, 3 rijders nodig. was shirts deze week fam. jansen. laat weten wie kan rijden",
        "pl": "do wszystkich rodziców u11 - trening od przyszłego tyg w śr 17:30, boisko 2. mecz wyjazdowy sob 9:00 w nowej wsi, zbiórka 8:15 pod klubem, potrzeba 3 kierowców. pranie strojów w tym tyg rodzina wiśniewskich. dajcie znać kto może jechać",
        "pt": "a todos os pais sub-11 - treino passa pra quarta 17:30 a partir da próxima semana, campo 2. jogo fora sáb às 9h em vila nova, encontro 8:15 no clube, precisamos de 3 condutores. lavar equipamentos esta semana família santos. digam quem pode levar",
        "tr": "u11 tüm velilere - antrenman haftaya itibaren çarşamba 17:30, saha 2. cumartesi saat 9da deplasman maçı yenidoğanda, buluşma 8:15 kulüpte, 3 şoför lazım. bu hafta forma yıkama yılmaz ailesinde. kim götürebilir yazsın",
    },
}

LANG_NAMES = {"en": "English", "de": "German", "es": "Spanish", "fr": "French", "it": "Italian",
              "nl": "Dutch", "pl": "Polish", "pt": "Portuguese", "tr": "Turkish"}
INSTRUCTIONS = {
    "simple": "Write it in simple {lang} that a non-native speaker can understand.",
    "casual": "Keep it casual and friendly.",
    "plain": "",
}


def main() -> None:
    for (sid, notes), (iid, ins) in itertools.product(NOTES.items(), INSTRUCTIONS.items()):
        for code, note in notes.items():
            lang = LANG_NAMES[code]
            prompt = (f"Turn my notes into a message I can send. Write it in {lang}. "
                      + ins.format(lang=lang) + f" Output only the message.\n\nMy notes:\n{note}")
            print(json.dumps({"id": f"notes|{code}|{sid}|{iid}", "lang": code, "scenario": "notes_" + sid,
                              "instruction": iid, "prompt": prompt}, ensure_ascii=False))


if __name__ == "__main__":
    main()

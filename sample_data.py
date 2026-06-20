# sample_data.py
# Simulated audience profiles and film content metadata

# Each audience profile = a textual description of what that audience segment enjoys.
# In production, these come from behavioral signals, watch history, ratings, etc.
AUDIENCE_PROFILES = [
    # Action / Thriller fans
    "Fast-paced action sequences, car chases, explosions, intense combat, superhero battles, crime thrillers, spy missions, heist films, adrenaline-pumping stunts",
    "Military action, war films, tactical operations, weapons, soldiers, battlefield drama, survivalist scenarios, Tom Clancy style thrillers",
    "Martial arts, kung fu, hand-to-hand combat, assassins, underground fighting tournaments, revenge action, Jason Statham type films",

    # Family / Animation
    "Animated films for children and families, talking animals, magical worlds, Disney and Pixar style, heartwarming stories, colorful animation, adventure for kids",
    "Family-friendly comedies, coming-of-age stories, kids on adventures, magical school settings, friendly monsters, fairy tales retold",
    "Animated superhero shows for kids, cartoon villains, young heroes saving the world, Saturday morning cartoon style",

    # Romance / Drama
    "Romantic comedies, love stories, meet-cute scenarios, relationship drama, weddings, Valentine's Day films, heartfelt emotion",
    "Period romance, historical love stories, Jane Austen adaptations, Victorian era drama, forbidden love across social classes",
    "Contemporary drama, relationship struggles, family conflict, emotional journeys, character-driven stories, indie films about human connection",

    # Horror / Thriller
    "Psychological horror, jump scares, haunted houses, supernatural entities, ghost stories, demonic possession, survival horror",
    "Slasher horror, serial killers, masked murderers, teens being chased, blood and gore, Halloween style horror",
    "Mystery thriller, whodunit, detective stories, murder investigations, plot twists, suspenseful crime novels adapted to screen",

    # Sci-Fi / Fantasy
    "Space exploration, alien civilisations, futuristic technology, dystopian worlds, robots and AI, Star Wars and Star Trek style epics",
    "Fantasy worlds, dragons, elves, swords and sorcery, epic quests, Game of Thrones style political intrigue, magic systems",
    "Time travel, parallel universes, mind-bending concepts, Christopher Nolan style cerebral sci-fi, Black Mirror type near-future stories",

    # Documentary / Factual
    "Nature documentaries, wildlife, David Attenborough narration, planet Earth, ocean life, endangered species, environmental issues",
    "True crime documentaries, unsolved murders, cult stories, prison documentaries, police investigations, Netflix crime docs",
    "Political documentaries, historical events, social justice issues, investigative journalism, world events, geopolitical analysis",
]

# Each content item = a film with its metadata concatenated as a rich text string
# In production, this includes synopsis, genre tags, cast, director, tone descriptors, etc.
SAMPLE_FILMS = [
    {
        "id": "F001",
        "title": "Iron Fist Rising",
        "metadata": "Action martial arts film. An underground fighter seeks revenge against the cartel that killed his family. Features intense hand-to-hand combat, gritty urban setting, revenge plot. Directed in the style of The Raid.",
    },
    {
        "id": "F002",
        "title": "Whiskers and Wonders",
        "metadata": "Animated family film. A kitten discovers she can talk and embarks on a magical journey across a colourful fantasy kingdom to find her missing family. Heartwarming, funny, suitable for all ages.",
    },
    {
        "id": "F003",
        "title": "The Quantum Heist",
        "metadata": "Sci-fi thriller. A team of scientists discover a way to steal from parallel universes. Mind-bending plot twists, futuristic gadgets, corporate espionage across dimensions. Christopher Nolan-esque cerebral thriller.",
    },
    {
        "id": "F004",
        "title": "Love in Tuscany",
        "metadata": "Romantic comedy. An American travel writer falls for a local Italian chef while on assignment. Beautiful countryside setting, charming love story, culinary culture, heartfelt comedy.",
    },
    {
        "id": "F005",
        "title": "The Last Outpost",
        "metadata": "Military action drama. A squad of soldiers must hold a remote mountain base against overwhelming enemy forces. Inspired by true events, intense tactical combat, brotherhood, sacrifice.",
    },
    {
        "id": "F006",
        "title": "Shadows in the Attic",
        "metadata": "Psychological horror. A family moves into a Victorian mansion and begins experiencing terrifying visions. Atmospheric dread, slow-burn horror, supernatural mystery, haunted house.",
    },
    {
        "id": "F007",
        "title": "Dragon's Oath",
        "metadata": "Epic fantasy. A young blacksmith's apprentice discovers he is the last dragon rider and must unite warring kingdoms against an ancient dark sorcerer. Swords, magic, political intrigue, epic battles.",
    },
    {
        "id": "F008",
        "title": "Oceans Uncharted",
        "metadata": "Nature documentary narrated by a legendary naturalist. Explores the deepest, least-known ocean trenches and the extraordinary creatures that live there. Stunning cinematography, environmental awareness.",
    },
    {
        "id": "F009",
        "title": "The Covenant of Blood",
        "metadata": "Slasher horror. A group of college students spend a weekend at an isolated lake house and are stalked by a masked killer. Classic horror tropes, tension-building, gore, jump scares.",
    },
    {
        "id": "F010",
        "title": "Byte by Byte",
        "metadata": "Documentary about the rise of artificial intelligence and big tech companies. Interviews with engineers, ethicists, and critics. Explores surveillance capitalism and the future of AI governance.",
    },
    {
        "id": "F011",
        "title": "Starfall",
        "metadata": "Space opera. Humanity's last colony ship makes contact with an alien civilisation while travelling to a distant star system. Epic space battles, diplomacy, first contact, futuristic world-building.",
    },
    {
        "id": "F012",
        "title": "Pride and Pretense",
        "metadata": "Period romance. Set in Regency-era England, a witty young woman of modest means navigates social expectations and an arranged marriage while falling for a brooding aristocrat. Jane Austen inspired.",
    },
    {
        "id": "F013",
        "title": "Crypto Killer",
        "metadata": "True crime documentary series. Investigates a series of murders connected to the cryptocurrency underworld. Dark web, anonymous transactions, international police investigation, shocking twists.",
    },
    {
        "id": "F014",
        "title": "Galaxy Pups",
        "metadata": "Animated kids series. Three adorable dogs are accidentally launched into space and must find their way home with the help of alien friends. Funny, adventurous, perfect for children aged 4–10.",
    },
    {
        "id": "F015",
        "title": "Chemical Sunset",
        "metadata": "An experimental art film about a painter's inner descent. Abstract visuals, no conventional narrative, avant-garde soundtrack, 18-minute runtime. Film festival circuit, niche art-house audience.",
    },
]

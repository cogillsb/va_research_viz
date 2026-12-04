
import pandas as pd
import re
import os
from Bio import Entrez
from itertools import batched
from pathlib import Path
from dotenv import load_dotenv
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import math
from elicit_interface import elicit_search
import time
def _efetch(db="pubmed", id=[], rettype="xml", retmode="text"):
    records = {}
    for i in range(1,5):
        try:
            handle = Entrez.efetch(db=db, id=id, rettype=rettype, retmode=retmode)
            records = Entrez.read(handle)
            handle.close()
            break
        except:
            if i > 2:
                return {}
            else:
                time.sleep(15)
    return records
                

def _esearch(db="pubmed", term="", retmax=50000):
    record = {}
    for i in range(1,5):
        try:
            handle = Entrez.esearch(db=db, term=term, retmax=retmax)
            record = Entrez.read(handle)
            handle.close()
            break
        except:
            if i > 2:
                return {}
            else:
                time.sleep(15)
    return record

          


def _elink(dbfrom="pubmed", LinkName="pubmed_pubmed_citedin", ids=[]):
    
    records = {}
    for i in range(1,5):
        try:            
            handle = Entrez.elink(dbfrom=dbfrom, LinkName=LinkName, id=ids)
            records = Entrez.read(handle)            
            handle.close()
            break
        except:
            if i > 2:
                return {}
            else:
                time.sleep(15)
    return records

def _study_texts(df_studies):
    """Combine the article fields used for TF-IDF matching and clustering."""
    text_fields = (
        "MeSH Terms",
        "Major MeSH Terms",
        "Title",
    )
    return pd.concat(
        [
            df_studies.get(field, pd.Series("", index=df_studies.index))
            .fillna("")
            .astype(str)
            for field in text_fields
        ],
        axis=1,
    ).agg(" ".join, axis=1)


def elicit_prompt(term):
    """
    Creating the elicit prompt.
    """
    prompt = f"""
    Give me just 10 breakthroughs in research, development, and clinical trials
    for the bringing of {term} to market and continued research as bullet points
    and not as a timeline. Use only high impact review articles.
    Give a list of citations.
    """

    return prompt




def assign_super_clusters(df_studies, descriptions):
    """Assign each article to the closest Elicit description using article text."""
    descriptions = [
        description.strip()
        for description in descriptions
        if description and description.strip()
    ]

    categories = []
    for description in descriptions:
        base_label = description
        label = base_label
        suffix = 2
        while label in categories:
            label = f"{base_label} ({suffix})"
            suffix += 1
        categories.append(label)

    study_texts = _study_texts(df_studies)
    has_study_texts = study_texts.str.strip().ne("")
    assignments = pd.Series("", index=df_studies.index, dtype="object")
    if not has_study_texts.any():
        return assignments

    corpus = study_texts[has_study_texts].tolist() + descriptions
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 3))
    vectors = vectorizer.fit_transform(corpus)
    article_vectors = vectors[:has_study_texts.sum()]
    category_vectors = vectors[has_study_texts.sum():]
    closest_categories = cosine_similarity(
        article_vectors, category_vectors
    ).argmax(axis=1)
    assignments.loc[has_study_texts] = [
        categories[i] for i in closest_categories
    ]
    return assignments


def _cluster_studies(df_studies):
    """Cluster article text within each bin and breakthrough group."""
    df_studies = df_studies.copy()
    cluster_labels = pd.Series(index=df_studies.index, dtype="object")
    next_cluster_id = 1
    junk_words = {
        "cells", "cell", "patient", "patients", "participant", "participants",
        "years", "placebo", "group", "chief", "outcomes", "human", "humans",
        "animals", "animal", "sup sup", "periodicals topic", "disease models"
    }

    for _, group in df_studies.groupby(
        ["Bin", "BreakthruCluster"], sort=False, dropna=False
    ):
        study_texts = _study_texts(group)
        has_study_texts = study_texts.str.strip().ne("")
        labeled_indices = group.index[has_study_texts]

        if not has_study_texts.any():
            cluster_labels.loc[group.index] = (
                f"No MeSH terms (Cluster {next_cluster_id})"
            )
            next_cluster_id += 1
            continue

        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 3))
        vectors = vectorizer.fit_transform(study_texts.loc[labeled_indices])
        distinct_terms = study_texts.loc[labeled_indices].nunique()
        cluster_count = min(
            max(1, int(math.sqrt(len(labeled_indices) / 4))),
            distinct_terms,
        )
        model = KMeans(
            n_clusters=cluster_count,
            init="k-means++",
            max_iter=200,
            n_init=10,
            random_state=42,
        )
        model.fit(vectors)

        terms = vectorizer.get_feature_names_out()
        major_mesh_terms = group.get(
            "Major MeSH Terms", pd.Series("", index=group.index)
        ).fillna("").astype(str)
        analyze = vectorizer.build_analyzer()
        labels_by_cluster = {}
        for cluster_number, center in enumerate(model.cluster_centers_):
            cluster_id = next_cluster_id
            next_cluster_id += 1
            cluster_indices = labeled_indices[model.labels_ == cluster_number]
            major_features = {
                feature
                for major_term in major_mesh_terms.loc[cluster_indices]
                for feature in analyze(major_term)
            }
            ranked_terms = [
                terms[index]
                for index in center.argsort()[::-1]
                if len(terms[index].split()) == len(set(terms[index].split()))
                and not any(
                    token in junk_words or token.isdigit()
                    for token in terms[index].split()
                )
                and len(terms[index].split()) >= 2
                and not re.search(r"\d", terms[index])
            ]
            ranked_terms.sort(key=lambda term: term not in major_features)

            label_terms = []
            for term in ranked_terms:
                term_tokens = set(term.split())
                redundant = False
                replaced = False
                for selected_index, selected_term in enumerate(label_terms):
                    selected_term_tokens = set(selected_term.split())
                    if term_tokens.issubset(selected_term_tokens):
                        redundant = True
                        break
                    if selected_term_tokens.issubset(term_tokens):
                        if (
                            selected_term in major_features
                            and term not in major_features
                        ):
                            redundant = True
                            break
                        label_terms[selected_index] = term
                        replaced = True
                        break
                    if term_tokens & selected_term_tokens:
                        redundant = True
                        break
                if redundant:
                    continue
                if not replaced:
                    label_terms.append(term)
                if len(label_terms) == 4:
                    break
            labels_by_cluster[cluster_number] = (
                f"{'; '.join(label_terms) or 'No MeSH terms'} "
                f"(Cluster {cluster_id})"
            )

        cluster_labels.loc[labeled_indices] = [
            labels_by_cluster[cluster_number]
            for cluster_number in model.labels_
        ]
        missing_indices = group.index[~has_study_texts]
        if len(missing_indices):
            cluster_labels.loc[missing_indices] = (
                f"No MeSH terms (Cluster {next_cluster_id})"
            )
            next_cluster_id += 1

    df_studies["Cluster"] = cluster_labels
   
    df_studies['clst_cnt'] = df_studies['Cluster'].map(dict(df_studies['Cluster'].value_counts()))
    df_studies.sort_values(by=['Bin', 'clst_cnt', 'Cluster'], ascending=False, inplace=True)
    df_studies.to_csv('rcheck.csv', index=False)

    cbin = df_studies.Bin.values[0]
    clst = df_studies.Cluster.values[0]
    cid = 1
    clusters = []
    for _, rw in df_studies.iterrows():
        if rw['Cluster'] != clst:
            cid += 1
            clst = rw['Cluster']
        if rw['Bin'] != cbin:
            cbin = rw['Bin']
            cid = 1
        
        clusters.append(re.sub(r"\bCluster \d+\b", f"Cluster {cid} {cbin}", rw['Cluster']))
        
    df_studies['Cluster'] = clusters
    df_studies.drop(columns=['clst_cnt'], inplace=True)

    return df_studies


def fetch_pmids_on_search_term(quer_comps):
    # Format query"        
    query = ' AND '.join(quer_comps)
  
    record = _esearch(db="pubmed", term=query, retmax=50000)
    if len(record) == 0:
        return []
    # Retrieved PubMed IDs (PMIDs)
    return record["IdList"]

def fetch_authors(auth_article):
    """
    Going through the tags and finding all the authors.
    """
    authors = []
    try:
        # Drill down to the author list and keep authors whose affiliation matches
        # Veterans Affairs or VA-based healthcare system naming patterns.
        va_re = re.compile(
            r"(?:\bVeterans Affairs\b|\bVA\b).*?(?:\bHealthcare System\b|\bHealth Care System\b)",
            flags=re.IGNORECASE,
        )
        for author in auth_article['MedlineCitation']['Article']['AuthorList']:
            for affil in author.get('AffiliationInfo', []):
                affiliation = str(affil.get('Affiliation', '')).strip()
                lower_affiliation = affiliation.lower()
                if (
                    'veterans affairs' in lower_affiliation
                    or 'va' in lower_affiliation
                    or va_re.search(affiliation)
                ):
                    authors.append(f"{author['ForeName']} {author['LastName']}")
    except Exception:
        pass
    return authors

def fetch_citations(cite_article):
    #Check the citations
    cites = []
    if cite_article['PubmedData']['ReferenceList']:
        for cite in cite_article['PubmedData']['ReferenceList'][0]['Reference']:
            if 'ArticleIdList' in cite:                
                for a in cite['ArticleIdList']:
                    if a.attributes['IdType'] == 'pubmed':
                        cites.append(a)
    
    return cites



def build_layer(pmids, lyr_bin, lyr_organism, degree, va_afil):
    print(lyr_bin)
    #Fetch all the records
    records = _efetch(db="pubmed", id=pmids, rettype="xml", retmode="text")
    if len(records) == 0:
        return pd.DataFrame(), pd.DataFrame(), []
    records = records['PubmedArticle']

    ids = []
    lyr_authors = []
    sources = []
    targets = []
    tbl_titles = []
    mesh_terms = []
    major_mesh_terms = []
    dates = []
    years = []
    abstracts = []
    #Run through the records
    for i, article  in enumerate(records):
        try:
            aid = str(article['MedlineCitation']['PMID'])
            mc_keys = article['MedlineCitation'].keys()
            date = None
            for dt in ['DateCompleted', 'DateRevised']:
                if dt in mc_keys:
                    date=article['MedlineCitation'][dt]
                    break

            if not date:
                mca_keys = article['MedlineCitation']['Article'].keys()
                for dt in ['PubDate', 'ArticleDate']:
                    if dt in mca_keys:
                        date=article['MedlineCitation']['Article'][dt]
                        if 'Day' not in date.keys():
                            date['Day'] = 1
                        break
            if not date:
             
                continue
            tbl_titles.append(article ['MedlineCitation']['Article']['ArticleTitle'])
            mesh_headings = article["MedlineCitation"].get("MeshHeadingList", [])
        except:
            continue


        ids.append(aid)
        #Add the authors
        authors = fetch_authors(article)
        lyr_authors.extend(authors)

        #Add the dates of publication
        
        dates.append(f'{date['Year']}-{date['Month']}-{date['Day']}')
        years.append(date['Year'])
        
        for cite in fetch_citations(article):
            if cite not in pmids:
                sources.append(cite)
                targets.append(aid)      

        #Add it to our table
        
        
        if "MeshHeadingList" in article["MedlineCitation"].keys():
            mesh_headings = article["MedlineCitation"].get("MeshHeadingList", [])
            article_major_mesh_terms = [
                str(mesh["DescriptorName"])
                for mesh in mesh_headings
                if mesh["DescriptorName"].attributes.get("MajorTopicYN") == "Y"
            ]
            mesh_terms.append(
                ", ".join(str(mesh["DescriptorName"]) for mesh in mesh_headings)
            )
        elif "KeywordList" in article["MedlineCitation"].keys():
            mesh_headings = article["MedlineCitation"].get("KeywordList", [])
            if len(mesh_headings)==1:
                mesh_headings = mesh_headings[0]
            print('mesh')
            print(len(mesh_headings))
            if len(mesh_headings) == 1:
                for mesh in mesh_headings[0]:
                    print(mesh)
            article_major_mesh_terms = [
                str(mesh["DescriptorName"])
                for mesh in mesh_headings
                if mesh.attributes.get("MajorTopicYN") == "Y"
            ]
            mesh_terms.append(
                ", ".join(str(mesh) for mesh in mesh_headings)
            )
        else:
            article_major_mesh_terms = []
            mesh_headings = []
        if len(mesh_headings) == 0:
            print(i)
            print(article)
            mesh_headings = article["MedlineCitation"].get("KeywordList", [])
            print('headings')
            print(mesh_headings)
        if len(mesh_headings) == 0:
            print(i)
            print(article)

        major_mesh_terms.append(", ".join(article_major_mesh_terms))


        if 'Abstract' in article['MedlineCitation']['Article'].keys():
            abstract_texts = (article['MedlineCitation']['Article']['Abstract']['AbstractText'])
            conclusion = " ".join(abstract_texts)
            for section in abstract_texts:
                if "conclusion" in section.attributes.get("Label", "").lower():
                    conclusion = str(section)
                    break
            abstracts.append(conclusion)        

            
        else:
            abstracts.append("")
            

    df_lyr_studies = pd.DataFrame({'ID': ids,
                                   'Title':tbl_titles,
                                   'MeSH Terms': mesh_terms,
                                   'Major MeSH Terms': major_mesh_terms,
                                   'Abstract': abstracts,
                                   'Date':dates,
                                   'Years': years,
                                   'Bin': lyr_bin,
                                   'Organism': lyr_organism,
                                   'VA_Afil': va_afil,  
                                   'Degree': degree
                                  })
    
    df_lyr_network = pd.DataFrame({'Source':sources, 'Target':targets})    
    
    
    return df_lyr_studies, df_lyr_network, lyr_authors

def filter_pmids(ids, query_filters):
    """
    Takes in a list of the clinical trial ids, forms a query for pubmed
    and returns a list of ids for all va studies
    """  
    filtered_ids = []
    # Loop in chunks of 1000
    for chunk in batched(ids, 1000):
        ####Finding published non_clinical studies####
        # Format query"
        id_query = f'({" OR ".join([f"{pmid}[UID]" for pmid in chunk])})'        
        query = ' AND '.join([id_query] + query_filters)
        record = _esearch(db="pubmed", term=query, retmax=50000)
        if len(record) == 0:
            return []

        # Retrieved PubMed IDs (PMIDs)
        filtered_ids.extend(record["IdList"])
        
    return filtered_ids

def build_network(term, progress_callback=None):
    #Term to be searched on
    #term = "glp-1"

    def update_progress(message):
        if progress_callback is not None:
            progress_callback(message)

    # Required by NCBI Entrez API
    Entrez.email = "cogillsb@kesho-ai.com"
    load_dotenv(Path(__file__).with_name(".env"))
    Entrez.api_key = os.getenv("NCBI_API_KEY")


    #Query filters for binning
    clinical_filter_query = '(Clinical Trial[Publication Type])'
    human_filter_query = '(Humans[MeSH])  NOT (Clinical Trial[Publication Type])'
    animal_filter_query = '(Animals[Mesh]) NOT (Humans[Mesh])  NOT (Clinical Trial[Publication Type])'
    va_filter_query = '((va funded[Filter]) OR (Veterans Affairs[ad])  OR (Department of Veterans Affairs[ad]) OR (VA[ad] AND Healthcare System[ad]))'
    non_va_filter_query = 'NOT ((va funded[Filter]) OR (Veterans Affairs[ad])  OR (Department of Veterans Affairs[ad]) OR (VA[ad] AND Healthcare System[ad]))'

    update_progress("Step 1 of 7: Searching PubMed for VA studies across three study types.")
    print("Step 1 of 7: Searching PubMed for VA studies across three study types.")
    clinical_studies = fetch_pmids_on_search_term([term, clinical_filter_query, va_filter_query])
    human_studies = fetch_pmids_on_search_term([term, human_filter_query, va_filter_query])
    animal_studies = fetch_pmids_on_search_term([term, animal_filter_query, va_filter_query])
    non_va_studies = fetch_pmids_on_search_term([term, non_va_filter_query])
    

    for st in [clinical_studies, human_studies, animal_studies, non_va_studies]:
        if len(st) == 0:
            update_progress("Failed to find relevant aricles. Please try again later or alter search term.")
            print("Failed to find relevant aricles. Please try again later or alter search term.")
            return pd.dataframe(), pd.DataFrame(), pd.dataframe(), pd.DataFrame(), [], []        


    update_progress("Step 2 of 7: Retrieving primary article details, abstracts, authors, and citations.")
    print("Step 2 of 7: Retrieving primary article details, abstracts, authors, and citations.")
    #For each group type build out the studies and pull in th authors
    df_clinical_studies, df_clinical_network, clinical_authors = build_layer(clinical_studies, 'clinical', 'Human', 1, 1)
    df_human_studies, df_human_network, human_authors = build_layer(human_studies, 'human', 'Human', 1,1)
    df_animal_studies, df_animal_network, animal_authors = build_layer(animal_studies, 'animal', 'Animal', 1,1)
    df_non_va_studies, df_non_va_network, _ = build_layer(non_va_studies, 'non_va', 'Non_VA', 1,0)
   
    #Check for any empty groups and halt progress 
    for std in [df_clinical_studies, df_human_studies, df_animal_studies, df_non_va_studies]:
        if len(std)==0:
            update_progress("Failed to build studies dataframe. Please try again later or alter search term.")
            print("Failed to build studies dataframe. Please try again later or alter search term.")
            return pd.dataframe(), pd.DataFrame(), pd.dataframe(), pd.DataFrame(), [], [] 

    #Pull out articles from the citation networks
    hum_pmids = filter_pmids(
            list(df_clinical_network.Source.unique()) + list(df_animal_network.Source.unique()),
            [va_filter_query, human_filter_query]
        )
    
    ani_pmids = filter_pmids(
            list(df_clinical_network.Source.unique()) + list(df_human_network.Source.unique()),
            [va_filter_query, animal_filter_query]
        )
    
    clin_pmids = filter_pmids(
            list(df_human_network.Source.unique()) + list(df_animal_network.Source.unique()),
            [va_filter_query, clinical_filter_query]
        )


    #Check for lack of secondary articles
    for pmid_lst in [hum_pmids, ani_pmids, clin_pmids]:
        if len(pmid_lst) == 0:
            update_progress("Failed to filter relevant aricles. Please try again later or alter search term.")
            print("Failed to filter relevant aricles. Please try again later or alter search term.")
            return pd.dataframe(), pd.DataFrame(), pd.dataframe(), pd.DataFrame(), [], []   


    #Filter the network datasets to include only the connections of interest
    df_clinical_network = df_clinical_network[df_clinical_network.Source.isin(hum_pmids + ani_pmids)]
    df_human_network = df_human_network[df_human_network.Source.isin(clin_pmids + ani_pmids)]
    df_animal_network = df_animal_network[df_animal_network.Source.isin(clin_pmids + hum_pmids)]
    df_non_va_network = df_non_va_network[df_non_va_network.Source.isin(clin_pmids + hum_pmids + ani_pmids)]

    update_progress("Step 3 of 7: Finding and retrieving studies cited by the primary articles.")
    print("Step 3 of 7: Finding and retrieving studies cited by the primary articles.")
    #Buld out secondary tables
    
    df_clinical_sec_studies, df_clinical_sec_network, clinical_sec_authors = build_layer(clin_pmids, 'clinical', 'Human', 2, 1)
    df_human_sec_studies, df_human_sec_network, human_sec_authors = build_layer(hum_pmids, 'human', 'Human', 2, 1)
    df_animal_sec_studies, df_animal_sec_network, animal_sec_authors = build_layer(ani_pmids, 'animal', 'Animal', 2,1)

    #Check for errors in building the secondary studies layers. 
    for std in [df_clinical_sec_studies, df_human_sec_studies, df_animal_sec_studies]:
        if len(std)==0:
            update_progress("Failed to build secondary studies dataframe. Please try again later or alter search term.")
            print("Failed to build secondary studies dataframe. Please try again later or alter search term.")
            return pd.dataframe(), pd.DataFrame(), pd.dataframe(), pd.DataFrame(), [], [] 
        
    #Filtering out studies in the sec networks
    df_clinical_sec_network = df_clinical_sec_network[
        (df_clinical_sec_network.Source.isin(list(df_human_studies.ID.values) + list(df_animal_studies.ID.values))) &
        (df_clinical_sec_network.Target.isin (list(df_clinical_studies.ID.values)))         
        ]
        
    df_human_sec_network = df_human_sec_network[
        (df_human_sec_network.Source.isin(list(df_clinical_studies.ID.values) + list(df_animal_studies.ID.values))) &
        (df_human_sec_network.Target.isin(list(df_human_studies.ID.values) ))
        ]
    
    df_animal_sec_network = df_animal_sec_network[
        (df_animal_sec_network.Source.isin(list(df_clinical_studies.ID.values) + list(df_human_studies.ID.values))) & 
         (df_animal_sec_network.Target.isin (list(df_animal_studies.ID.values)))
        ]
    
    update_progress("Step 4 of 7: Combining studies and generating breakthrough descriptions.")
    print("Step 4 of 7: Combining studies and generating breakthrough descriptions.")
    df_studies = pd.concat([
            df_clinical_studies,
            df_human_studies,
            df_animal_studies,
            df_non_va_studies,
            df_clinical_sec_studies,
            df_human_sec_studies,
            df_animal_sec_studies
        ])

    df_network = pd.concat([
            df_clinical_network,
            df_human_network,
            df_animal_network,
            df_clinical_sec_network,
            df_human_sec_network,
            df_animal_sec_network,
            df_non_va_network
        ])

    #Clean out junck
    df_studies.drop_duplicates(subset=['ID'], keep='first', inplace=True, ignore_index=True)
    df_network.drop_duplicates(keep='first', inplace=True, ignore_index=True)

    
    authors = list(
            set(
                clinical_authors +
                human_authors +
                animal_authors +
                clinical_sec_authors +
                human_sec_authors +
                animal_sec_authors
            )
        )

    #Fetching the breakthrough descriptions
    breakthrough_descriptions, status = elicit_search(term)
    if len(breakthrough_descriptions)==0:
        update_progress(f"{status} Please try again later or alter search term.")
        print(f"{status} Please try again later or alter search term.")
        return pd.dataframe(), pd.DataFrame(), pd.dataframe(), pd.DataFrame(), [], []
     
    df_studies['BreakthruCluster'] = assign_super_clusters(
        df_studies, breakthrough_descriptions
    )

    update_progress("Step 5 of 7: Clustering studies by MeSH terms within breakthrough groups.")
    print("Step 5 of 7: Clustering studies by MeSH terms within breakthrough groups.")

    df_studies = _cluster_studies(df_studies)

    update_progress("Step 6 of 7: Linking clusters and calculating citation strength.")
    print("Step 6 of 7: Linking clusters and calculating citation strength.")
    
    #Recalc edges
    df_network_test = df_network.copy(deep=True)
    df_network_test = pd.merge(df_network_test, df_studies[['ID', 'Cluster']], left_on='Source', right_on='ID', how='left')
    df_network_test = df_network_test.rename(columns={"Cluster": "Source_cluster"})
    df_network_test.drop(columns=['ID'], inplace=True)
    df_network_test = pd.merge(df_network_test, df_studies[['ID', 'Cluster']], left_on='Target', right_on='ID', how='left')
    df_network_test = df_network_test.rename(columns={"Cluster": "Target_cluster"})
    df_network_test.drop(columns=['ID'], inplace=True)
    df_edges = df_network_test.groupby(['Source_cluster', 'Target_cluster']).size().reset_index(name='count')
    cluster_pattern = r"\(Cluster\s+\d+\s+([A-Za-z_]+)\)"
    source_cluster_parts = df_edges["Source_cluster"].astype("string").str.extract(cluster_pattern)
    target_cluster_parts = df_edges["Target_cluster"].astype("string").str.extract(cluster_pattern)
    same_cluster = (
        source_cluster_parts.notna().all(axis=1)
        & target_cluster_parts.notna().all(axis=1)
        & source_cluster_parts.eq(target_cluster_parts).all(axis=1)
    )
    df_edges = df_edges.loc[~same_cluster]
    #df_edges = df_edges[df_edges["Source_cluster"].astype("string").str.extract(cluster_pattern) != df_edges["Target_cluster"].astype("string").str.extract(cluster_pattern)]
    df_nodes = df_studies.groupby(['Bin', 'Cluster', 'BreakthruCluster']).size().reset_index(name='count')     
    
    records = _elink(dbfrom="pubmed", LinkName="pubmed_pubmed_citedin", ids=list(df_studies.ID.values))
    if len(records)==0:
        update_progress("Failed to calculate citation strength. Please try again later or alter search term.")
        print("Failed to calculate citation strength. Please try again later or alter search term.")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), [], []     
    
    cites = []
    for r in records:
        if r['LinkSetDb']:
            cites.append(len(r['LinkSetDb'][0]['Link']))
        else:
            cites.append(0)
    df_studies['Strength'] = cites
    # df_studies.sort_values(by='Strength', ascending=False, inplace=True)

    #A coulple of last minute checks
    for frame in [df_studies, df_network, df_edges, df_nodes]:
        if len(frame)==0:
            update_progress("Network build failed. Please try again later or alter search term.")
            print("Network build failed. Please try again later or alter search term.")
            return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), [], []

        
    for lst in [authors, breakthrough_descriptions]:
        if len(lst)==0:
            update_progress("Network build failed. Please try again later or alter search term.")
            print("Network build failed. Please try again later or alter search term.")
            return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), [], []  
    
    return df_studies, df_network, df_edges, df_nodes, authors, breakthrough_descriptions

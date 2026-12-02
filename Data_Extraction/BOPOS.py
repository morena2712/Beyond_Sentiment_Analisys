from metacontentlibraryapi import MetaContentLibraryAPIClient as client

params={"q": "bodypositivity (plussize|chubby|curvy)-(clothing fitness fit muscle)", "fields":"id, name, username, account_type, follower_count, biography"}

account_BoPos= client.post("instagram/accounts/job", params=params)

import time

time.sleep(60)

job=client.get_async_job(account_BoPos.json()["id"])
dati=job.get_data()

micro_influencer_BoPos=[
    account for account in dati
    if 1000 <= account.get("follower_count",0) <=100000]

macro_influencer_BoPos=[
    account for account in dati
    if 100000 <= account.get("follower_count",0)<=1000000
]

account_ids=[post.get("id") for post in dati if "id" in post]
micro_influencer_ids=[post.get("id") for post in micro_influencer_BoPos if "id" in post]
macro_influencer_ids=[post.get("id") for post in macro_influencer_BoPos if "id" in post]

params={"fields":"id, text, creation_time, statistics, hashtags, lang, post_owner.id", "content_types":"photos", "lang":"en", "account_ids": macro_influencer_ids[0:14]}

post_macro=client.post(path="instagram/posts/job", params=params)

time.sleep(60)

params={"fields":"id, text, creation_time, statistics, hashtags, lang, post_owner.id", "content_types":"photos", "lang":"en", "account_ids": micro_influencer_ids[0:16]}

post_micro=client.post(path="instagram/posts/job", params=params)

time.sleep(60)

job_post_macro= client.get_async_job(post_macro.json()["id"])
dati_post_macro=job_post_macro.get_data()

time.sleep(60)

job_post_micro= client.get_async_job(post_micro.json()["id"])
dati_post_micro=job_post_micro.get_data()

post_macro_ids=[post.get("id") for post in dati_post_macro if "id" in post]
post_micro_ids=[post.get("id") for post in dati_post_micro if "id" in post]

def posts_per_account(posts_list,max_per_account=75):
    post_rimasti=[]
    post_visti=set()
    account_contati={}
    for post in posts_list:
        post_id=post.get("id")
        account_info=post.get("post_owner", {})
        account_id=account_info.get("id")
        if post_id in post_visti:
            continue
        if account_id not in account_contati:
            account_contati[account_id]=0
        if account_contati[account_id]<max_per_account:
            post_rimasti.append(post)
            post_visti.add(post_id)
            account_contati[account_id] +=1
    return post_rimasti

final_macro_post=posts_per_account(dati_post_macro, max_per_account=75)
final_micro_post=posts_per_account(dati_post_micro, max_per_account=75)

post_macro_ids=[post.get("id") for post in final_macro_post if "id" in post]
post_micro_ids=[post.get("id") for post in final_micro_post if "id" in post]

from metacontentlibraryapi import MetaContentLibraryAPIAsyncUtils as async_utils

parent_ids= post_macro_ids

for i in range(0,len(parent_ids), 250):
    current_parent_id=parent_ids[i:i+250]
    print(current_parent_id)
    commenti_macro=client.post(path="instagram/comments/job", params={"parent_ids": current_parent_id, "fields":"text,creation_time,statistics,lang, post_id", "lang":"en", "fetch_all":1})
    time.sleep(60)

commenti_micro=client.post(path="instagram/comments/job", params={"parent_ids": post_micro_ids, "fields":"text,creation_time,statistics,lang, post_id", "lang":"en", "fetch_all":1})

time.sleep(60)

job_commenti_macro= client.get_async_job(commenti_macro.json()["id"])
dati_commenti_macro=job_commenti_macro.get_data()

time.sleep(60)

job_commenti_micro= client.get_async_job(commenti_micro.json()["id"])
dati_commenti_micro=job_commenti_micro.get_data()

import json
with open("commenti_micro_BoPos.json","w") as f:
    json.dump(dati_commenti_micro, f, indent=4)

with open("commenti_macro_BoPos.json","w") as f:
    json.dump(dati_commenti_macro, f, indent=4)

from metacontentlibraryapi import MetaContentLibraryAPIMultimediaUtils as utils

post_ids=post_macro_ids+post_micro_ids
for i in range(0,len(post_ids), 10):
    current_post_id=post_ids[i:i+10]
    print(current_post_id)
    utils.download_multimedia_by_content_ids(current_post_id)
    time.sleep(60)

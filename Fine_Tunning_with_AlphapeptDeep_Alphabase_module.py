import pandas as pd
import torch
import os
from peptdeep.pretrained_models import ModelManager
import os
import pandas as pd
import numpy as np
import tempfile
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from alphabase.spectral_library.reader import LibraryReaderBase
from sklearn.model_selection import train_test_split
torch.set_num_threads(13)
torch.set_num_interop_threads(2)

#Performing the folders in the Output: 
os.chdir(r"C:\Users\Adrian\OneDrive - UAB\TFM_AM\Output_python")
base_folder = "Output_Adrian_script"
models = ["train_80", "pretrained"]
folders = [
    "Models",
    "Fragment_intensity",
    "Structure_training_dataset", 
    "Metrics",
    "Precursor_library", 
    "plots_normalizations"
]
for folder in folders:
    os.makedirs(os.path.join(base_folder, folder), exist_ok=True)

for m in models:
    os.makedirs(os.path.join(base_folder,"Models",m),exist_ok=True)
    os.makedirs(os.path.join(base_folder,"Models",m, "Predicted"),exist_ok=True)
    os.makedirs(os.path.join(base_folder,"Models",m,"Describe"),exist_ok=True)
        
print("Output_Adrian_script has been created successfully in "+str(base_folder))

#Charging the different libraries and number of rows for each dataset: 
print("Charging the libraries")
plaque_Nicoline = pd.read_csv(
    r"C:\Users\Adrian\OneDrive - UAB\TFM_AM\Imput_files\Libraries\Plaque_TissueSections_Nicoline_library.tsv",
    sep="\t"
)

shsy5y_Luke = pd.read_csv(
    r"C:\Users\Adrian\OneDrive - UAB\TFM_AM\Imput_files\Libraries\SHSY5Y_cells_Luke_library.tsv",
    sep="\t"
)

stroke_mouse_fractioned = pd.read_csv(
    r"C:\Users\Adrian\OneDrive - UAB\TFM_AM\Imput_files\Libraries\Stroke_mouse_Fractionated_Jiani_library.tsv",
    sep="\t"
)

wt_mouse_cathepsine = pd.read_csv(
    r"C:\Users\Adrian\OneDrive - UAB\TFM_AM\Imput_files\Libraries\WT_Mouse_CathepsinTreated_Jiani_library.tsv",
    sep="\t"
)
print("Libraries charged")

#Adding the column rawn_name for each library it´necessary in order to alphabase can do the RT normalization for each library: 
#plaque_Nicoline["ReferenceRun"] = "plaque"
#shsy5y_Luke["ReferenceRun"] = "shsy5y"
#stroke_mouse_fractioned["ReferenceRun"] = "stroke"
#wt_mouse_cathepsine["ReferenceRun"] = "wt"


charged_list = [
    ("plaque_Nicoline", plaque_Nicoline),
    ("shsy5y_Luke", shsy5y_Luke),
    ("stroke_mouse_fractioned", stroke_mouse_fractioned),
    ("wt_mouse_cathepsine", wt_mouse_cathepsine)
]

#Deleting MC>3: 
# Deleting MC > 3 (más de 3 K/R en total)
filtered_charged_list = []
print("Deleting MC>3 for each charged file")
for name, file in charged_list:
    filtered_file = file[file["PeptideSequence"].str.count("[KR]") <= 3]
    filtered_file["RT"] = filtered_file["AverageExperimentalRetentionTime"]
    filtered_file.drop(columns=["NormalizedRetentionTime", "AverageExperimentalRetentionTime"], errors="ignore", inplace=True)
    filtered_charged_list.append((name, filtered_file))
    print(f"{name}:")
    print("  min RT:", filtered_file["RT"].min())
    print("  max RT:", filtered_file["RT"].max())

charged_list = filtered_charged_list

for name, file in charged_list: 
    print(f"The number of rows of {name} is:")
    print(file.shape)
    print(file.columns)
    print(file.head())


print("\nSelecting best reference dataset (RT + overlaps)...\n")

results = []
names = []
rt_scores = []
overlaps_list = []
final_scores = []

for name_i, df_i in charged_list:

    # =========================
    # 1. SCORE RT
    # =========================
    rt = df_i["RT"].values
    rt_range = np.max(rt) - np.min(rt)
    rt_std = np.std(rt)

    rt_score = rt_std / rt_range if rt_range != 0 else 0

    # =========================
    # 2. OVERLAPS
    # =========================
    total_overlap = 0

    for name_j, df_j in charged_list:

        if name_i == name_j:
            continue

        merged = df_i.merge(
            df_j,
            on=["PeptideSequence", "ModifiedPeptideSequence", "PrecursorCharge"]
        )

        total_overlap += merged.shape[0]

    # =========================
    # 3. SCORE FINAL
    # =========================
    final_score = rt_score * np.log1p(total_overlap)

    print(f"{name_i}")
    print(f"  RT score = {rt_score:.5f}")
    print(f"  overlap = {total_overlap}")
    print(f"  FINAL score = {final_score:.5f}")
    print("---------------------------")

    # guardar valores
    results.append((name_i, final_score))
    names.append(name_i)
    rt_scores.append(rt_score)
    overlaps_list.append(total_overlap)
    final_scores.append(final_score)

# =========================
# 4. PLOT (FUERA DEL LOOP)
# =========================
plt.figure(figsize=(7,6))

# colorear el mejor
best_idx = final_scores.index(max(final_scores))
colors = ["red" if i == best_idx else "blue" for i in range(len(names))]

plt.scatter(
    overlaps_list,
    rt_scores,
    s=[fs * 200 for fs in final_scores],
    c=colors
)

# etiquetas
for i, name in enumerate(names):
    plt.text(overlaps_list[i], rt_scores[i], name)

plt.xlabel("Total overlaps")
plt.ylabel("RT score (std / range)")
plt.title("Reference dataset selection")

plt.grid()
plt.savefig(r"C:/Users/Adrian/OneDrive - UAB/TFM_AM/Output_python/Output_Adrian_script/plots_normalizations/reference_sleection.png", dpi=300, bbox_inches="tight")
plt.close()

# =========================
# 5. SELECCIÓN FINAL
# =========================
best_name = sorted(results, key=lambda x: x[1], reverse=True)[0][0]

print(f"\nBest reference selected: {best_name}")

# obtener dataframe
for name, df in charged_list:
    if name == best_name:
        ref_name = name
        ref_df = df
        break


new_charged_list = []

# =========================
# 2. Loop datasets
# =========================
for name, df in charged_list:

    #no tocar referencia
    if name == ref_name:
        new_charged_list.append((name, df))
        continue

    print(f"\nProcessing: {name}")

    # =========================
    # 3. MERGE (repetidos)
    # =========================
    merged = ref_df.merge(
        df,
        on=["PeptideSequence", "ModifiedPeptideSequence", "PrecursorCharge"],
        suffixes=("_ref", "_other")
    )

    print("Merged size:", merged.shape)

    #seguridad
    if merged.shape[0] < 100:
        print("WARNING: very few common precursors")
        new_charged_list.append((name, df))
        continue

    # =========================
    # 4. RT para regresión
    # =========================
    X = merged["RT_other"].values.reshape(-1, 1)
    y = merged["RT_ref"].values

    # =========================
    # 5. REGRESIÓN
    # =========================
    model = LinearRegression().fit(X, y)

    a = model.coef_[0]
    b = model.intercept_

    print(f"a = {a}, b = {b}")

    # =========================
    # 6. PLOT (opcional pero recomendado)
    # =========================
    plt.figure(figsize=(5,5))
    plt.scatter(X, y, s=1)

    x_line = X.flatten()
    y_line = a * x_line + b

    plt.plot(x_line, y_line)

    plt.xlabel("RT_other")
    plt.ylabel("RT_ref")
    plt.title(f"{name} vs {ref_name}")
    plt.savefig(f"C:/Users/Adrian/OneDrive - UAB/TFM_AM/Output_python/Output_Adrian_script/plots_normalizations/{name}_VS_{ref_name}.png", dpi=300, bbox_inches="tight")
    plt.close()

    # =========================
    # 7. TRANSFORMACIÓN
    # =========================
    df.loc[:, "RT"] = a * df["RT"] + b

    new_charged_list.append((name, df))

# =========================
# 8. actualizar lista
# =========================
charged_list = new_charged_list



#Binding the datasets in one dataset: 
def bind(libraries):
    final_lib = pd.concat([df for name, df in libraries], ignore_index=True)
    return final_lib

#Repeated Precursors and idx: 
def precursor(library_precursor): 
    duplicates=library_precursor[library_precursor.duplicated(
        subset=["sequence", "charge", "mods", "mod_sites"],
        keep=False
    )]

    return duplicates

def out_tryptic_peptides(precursor): 
    sequences=[]
    sequences_idx=[]

    for i, seq in enumerate(precursor["sequence"]):
         if seq.endswith(("K","R")): #drop out Tryptic peptides
             continue
         else: 
             sequences_idx.append(i)
             sequences.append(seq)

    precursor_df=precursor.iloc[sequences_idx]

    return precursor_df

def count_KR_charge(df):
    
    # K/R counting with grouping 
    result = (
        df.groupby([df["sequence"].str.count("[KR]"), df["charge"]])
        .size()
        .reset_index(name="count")
        .rename(columns={"sequence": "KR_count"})
        .sort_values(["KR_count", "charge"])
    )

    print("\n===== KR vs CHARGE COUNTS =====")
    print(result)
    return result

def classify_peptides(dataset, column):

    group_1A_idx = []
    group_1B_idx = []
    group_2A_idx = []
    group_2B_idx = []

    seq_group_1B = []
    seq_group_2B = []

    for i, seq in enumerate(dataset[column]):

        # Deleting Tryptic Peptides 
        if seq.endswith(("K","R")):
            continue

        # K/R interanl 
        internal_seq = seq[1:-1]
        n_internal_KR = sum(aa in ("K","R") for aa in internal_seq)

        has_internal_K_R = n_internal_KR > 0

        if seq.startswith(("K","R")):

            #GROUP  1 (TrypN)
            if has_internal_K_R:
                group_1B_idx.append(i)
                seq_group_1B.append(seq)
            else:
                group_1A_idx.append(i)
        else:
            # GROUP 2 (N-term)
            if has_internal_K_R:
                group_2B_idx.append(i)
                seq_group_2B.append(seq)
            else:
                group_2A_idx.append(i)

    dataset_1A = dataset.iloc[group_1A_idx]
    dataset_1B = dataset.iloc[group_1B_idx]
    dataset_2A = dataset.iloc[group_2A_idx]
    dataset_2B = dataset.iloc[group_2B_idx]

    return dataset_1A, dataset_1B, dataset_2A, dataset_2B

def fragger_to_alphapept(dataset):

    tmp = tempfile.NamedTemporaryFile(suffix=".tsv", delete=False)
    dataset.to_csv(tmp.name, sep="\t", index=False)
    tmp.close()
    lib = LibraryReaderBase(rt_unit="second")
   #Adding PTM unknown for peptdeep 
    from alphabase.constants.modification import add_new_modifications
    from peptdeep.settings import update_all_mod_features

    #Function in order to add new modification uknown for PeptDeep (It has been introduced due to a warning for an unknown PTM for alphabase): 
    add_new_modifications({
    "Pyro-glu@Q^Any_N-term": {
        "composition": "H(-3)N(-1)"
    }
        })
    
    #Function to map our modification in ur dtaset with Unimod string: 
    lib.add_modification_mapping({
    "Pyro-glu@Q^Any_N-term": ["Q(UniMod:28)"]
    })

    #It´very important for the updating of the PTM to Alphapeptdeep. 
    update_all_mod_features()

    lib.import_file(tmp.name)

    precursor_df = lib.precursor_df.copy()
    fragment_mz_df = lib.fragment_mz_df.copy()
    fragment_intensity_df = lib.fragment_intensity_df.copy()

    return precursor_df, fragment_intensity_df, fragment_mz_df

def split_by_sequence(precursor_df):

    unique_seqs = precursor_df["sequence"].unique()
    print("Total unique sequences:", len(unique_seqs))
          

    train_seqs, test_seqs = train_test_split(
        unique_seqs,
        test_size=0.2,
        random_state=42
    )

    print("Train unique sequences:", len(train_seqs))
    print("Test unique sequences:", len(test_seqs))

    train_df = precursor_df[precursor_df["sequence"].isin(train_seqs)].reset_index(drop=True)
    test_df = precursor_df[precursor_df["sequence"].isin(test_seqs)].reset_index(drop=True)

    return train_df, test_df


def training_function_intern_validation(psm_with_split_to_train, fragment_intensity_df, output_folder, epoch_to_train_ms2 = 1, warmup_epoch_to_train_ms2 = 0, epoch_to_train_rt_ccs = 1,warmup_epoch_to_train_rt_ccs = 0):

    psm_with_split_to_train = pd.DataFrame(psm_with_split_to_train).reset_index(drop=True).copy()

    model_mgr = ModelManager(device="cpu", mask_modloss=True)

    # -------------------
    # MS2 parameters
    # -------------------
    model_mgr.epoch_to_train_ms2 = epoch_to_train_ms2 #(by default=20)
    model_mgr.warmup_epoch_to_train_ms2 = warmup_epoch_to_train_ms2 #(by default=10)
    model_mgr.batch_size_to_train_ms2 = 512
    model_mgr.lr_to_train_ms2 = 1e-4

    # -------------------
    # RT + CCS parameters
    # -------------------
    model_mgr.epoch_to_train_rt_ccs = epoch_to_train_rt_ccs #(by default=40)
    model_mgr.warmup_epoch_to_train_rt_ccs = warmup_epoch_to_train_rt_ccs #(by default=10)
    model_mgr.batch_size_to_train_rt_ccs = 64 #(Attention)
    model_mgr.lr_to_train_rt_ccs = 1e-4

    # -------------------
    # PSM sampling
    # -------------------
    model_mgr.psm_num_to_train_ms2 = int(len(psm_with_split_to_train))
    model_mgr.psm_num_per_mod_to_train_ms2 = 50
    model_mgr.psm_num_to_test_ms2 = 0
    model_mgr.psm_num_to_train_rt_ccs = int(len(psm_with_split_to_train))
    model_mgr.psm_num_per_mod_to_train_rt_ccs = 50
    model_mgr.psm_num_to_test_rt_ccs = 0

    # -------------------
    # Other hyperparameters
    # -------------------
    model_mgr.top_n_mods_to_train = 10
    model_mgr.instrument = "TIMSTOF"
    model_mgr.nce = 30
    model_mgr.use_grid_nce_search = False
    model_mgr.train_verbose = True
    model_mgr._train_psm_logging = True
    torch.backends.mkldnn.enabled = False #If you use the GPU it´better put it in True.

    print("Starting MS2 training...")
    model_mgr.train_ms2_model(
    psm_with_split_to_train,
    fragment_intensity_df
    )
    print("Finished MS2 training...")

    print("Starting RT training...")
    model_mgr.train_rt_model(psm_with_split_to_train)
    print("Finished RT training...")

    print("Starting CCS training...")
    model_mgr.train_ccs_model(psm_with_split_to_train)
    print("Finished CCS training...")
    print("Saving models...")
    model_mgr.save_models(output_folder)
    print("Models saved...")
    
def external_validation_and_predict(output_folder,precursor_test_df,test_fragment_intensity_df):
    model_mgr = ModelManager(device="CPU", mask_modloss=True)
    ms2_file = os.path.join(output_folder,"ms2.pth")
    rt_file = os.path.join(output_folder,"rt.pth")
    ccs_file = os.path.join(output_folder,"ccs.pth")
    
    precursor_test_df = precursor_test_df.copy()

    model_mgr.load_external_models(ms2_model_file = ms2_file if os.path.exists(ms2_file) else None,rt_model_file = rt_file if os.path.exists(rt_file) else None,ccs_model_file = ccs_file if os.path.exists(ccs_file) else None)
    print("MS2 model object:", model_mgr.ms2_model)
    print("Model id:", id(model_mgr.ms2_model))
    print("VALIDATION OF THE TRAINED MODELS")

    if model_mgr.rt_model is None:
        raise ValueError("RT model not loaded!")

    if model_mgr.ccs_model is None:
        raise ValueError("CCS model not loaded!")
    
    if model_mgr.ms2_model is not None: 
       print("Starting ms2_test...")
       _, ms2_describe, predict_ms2_df=model_mgr.ms2_model.test(precursor_df=precursor_test_df,fragment_intensity_df=test_fragment_intensity_df, default_instrument="TIMSTOF")

    if model_mgr.rt_model  is not None: 
        print("Starting Rt test...")
        rt_describe,predict_rt_df=model_mgr.rt_model.test(precursor_df=precursor_test_df)

    if model_mgr.ccs_model is not None: 
        print("Starting ccs test...")
        ccs_describe,predict_ccs_df=model_mgr.ccs_model.test(precursor_df=precursor_test_df)

    return predict_ms2_df,predict_ccs_df,predict_rt_df, ms2_describe, rt_describe, ccs_describe


def pretrained_validation_and_predict(precursor_test_df,
                                      test_fragment_intensity_df,
                                      instrument="TIMSTOF",
                                      device="CPU",
                                      default_nce=30.0,
                                      batch_size_ccs_rt=64,
                                      batch_size=1024):

    model_mgr = ModelManager(device=device, mask_modloss=True)

    precursor_test_df = precursor_test_df.copy()

    print("VALIDATION OF RETRAINED MODEL (BASELINE)")

    # MS2
    _, ms2_describe, predict_ms2_df = model_mgr.ms2_model.test(
        precursor_df=precursor_test_df,
        fragment_intensity_df=test_fragment_intensity_df,
        default_instrument=instrument,
        default_nce=default_nce
    )

    # RT
    rt_describe,predict_rt_df = model_mgr.rt_model.test(
        precursor_df=precursor_test_df,
        batch_size=batch_size_ccs_rt
    )

    # CCS
    ccs_describe,predict_ccs_df = model_mgr.ccs_model.test(
        precursor_df=precursor_test_df,
        batch_size=batch_size_ccs_rt
    )

    return predict_ms2_df, predict_ccs_df, predict_rt_df, ms2_describe, rt_describe, ccs_describe

def save_results(results,structure_df, precursor_repeated_df, base_output_folder, fragment_intensity_df):

    for model_name, datasets in results.items():

        for dataset_name, data in datasets.items():

           
            pred_folder = os.path.join(base_output_folder, "Metrics", model_name, "Predicted", dataset_name)
            desc_folder = os.path.join(base_output_folder, "Metrics", model_name, "Describe", dataset_name)

            os.makedirs(pred_folder, exist_ok=True)
            os.makedirs(desc_folder, exist_ok=True)

            
            data["ms2"].to_csv(os.path.join(pred_folder, "predicted_ms2.csv"), index=False)
            data["rt"].to_csv(os.path.join(pred_folder, "predicted_rt.csv"), index=False)
            data["ccs"].to_csv(os.path.join(pred_folder, "predicted_ccs.csv"), index=False)

           
            data["ms2_desc"].to_csv(os.path.join(desc_folder, "describe_ms2.csv"))
            data["rt_desc"].to_csv(os.path.join(desc_folder, "describe_rt.csv"))
            data["ccs_desc"].to_csv(os.path.join(desc_folder, "describe_ccs.csv"))
    
    
    structure_folder=os.path.join(base_output_folder,"Structure_training_dataset")
    os.makedirs(structure_folder,exist_ok=True)

    for name,df in structure_df.items():
        df.to_csv(os.path.join(structure_folder,f"{name}.csv"), index=False)

    precursor_folder=os.path.join(base_output_folder,"Precursor_library")
    os.makedirs(precursor_folder,exist_ok=True)

    for name,df in precursor_repeated_df.items():
        df.to_csv(os.path.join(precursor_folder,f"{name}.csv"), index=False)
    

    fragment_folder = os.path.join(base_output_folder, "Fragment_intensity")
    os.makedirs(fragment_folder, exist_ok=True)
    fragment_intensity_df.to_csv(os.path.join(fragment_folder,"fragment_intensities.csv"), index=False)


    print("All has been stored")

#Binding libraries: 
print("The libraries are binding")
final_lib=bind(charged_list)

print("The libraries have been binded")
print("The shape of the binded library is: "+str(final_lib.shape))



#Transformation of the new library to AlphaPeptDeep: 
precursor_df, fragment_intensity_df, fragment_mz_df=fragger_to_alphapept(final_lib)
print(
    "The transformation from the binded library to AlphaPeptDeep have been completed\n"
    + "and the shape of the precursor data.frame is " + str(precursor_df.shape) + "\n"
    + "The shape of fragment_Intensity is: " + str(fragment_intensity_df.shape)
)


#Splitting the precursor_df: 
print("The splitting of the precursor_df is performing")
train_80, test_20=split_by_sequence(precursor_df)
print("The splitted has been completed\n"
      "and the sahpe of train_80 is: "+str(train_80.shape)+"\n"
      "The shape of test_20 is: "+str(test_20.shape)
      )

#Out Tryptyc peptide in order to introduce bias to the models to N-Terminomics datasets: 
print("Deleting tRyptycs peptides in train.df and test.df in order to introduce bias to the models to N-Terminomics datasets")
train_80_tryp=out_tryptic_peptides(train_80)
test_20_tryp=out_tryptic_peptides(test_20)
print("The Deletion has been finished and the shape of train_80 without tryptic peptides is:\n"
      +str(train_80_tryp.shape)+"and the sahpe in test_20 without tryptic peptides is:\n"
      +str(test_20_tryp.shape))

#Classify the peptides for the test_df: 
print("Performing to a clasification of the peptides in order to analyze them in the internal Validation")
test_1A, test_1B, test_2A, test_2B=classify_peptides(test_20_tryp,"sequence")
test_1C = pd.concat([test_1A, test_1B]).reset_index(drop=True)
test_2C = pd.concat([test_2A, test_2B]).reset_index(drop=True)

print("The shapes of 1A is: " +str(test_1A.shape)+ ". The shape of 1B is: "+str(test_1B.shape)+"\n"
      "The shape of 2A is: "+str(test_2A.shape)+". The sape of 2B is: "+str(test_2B.shape)+"\n"
      "The shape of 1C is: "+str(test_1C.shape)+". The shape of 2C is "+str(test_2C.shape))

#Trining of the three models:MS2,CCS and RT for the train_80: 
print("The traininig is starting right now")
training_function_intern_validation(train_80_tryp, fragment_intensity_df,r"G:\TFM-UCPH\Coding\Output_Adrian_script\Models\train_80", 30,6,50,6)
print("The training has been finished")

#External_validation_and_predict with the test datasets: 
print("The external validation is strating right now")
models = {
    "train_80": r"G:\TFM-UCPH\Coding\Output_Adrian_script\Models\train_80",
}
datasets_test = {
    "20": test_20_tryp,
    "1A": test_1A,
    "1B": test_1B,
    "1C": test_1C,
    "2A": test_2A,
    "2B": test_2B,
    "2C": test_2C
}

results = {}

for model_name, model_path in models.items():

    results[model_name] = {}

    for dataset_name, dataset_df in datasets_test.items():

        print(f"Running {model_name} on {dataset_name}")

        (predict_ms2,
         predict_ccs,
         predict_rt,
         ms2_desc,
         rt_desc,
         ccs_desc) = external_validation_and_predict(
            output_folder=model_path,
            precursor_test_df=dataset_df,
            test_fragment_intensity_df=fragment_intensity_df
        )

        results[model_name][dataset_name] = {
        "ms2": predict_ms2.copy(),
        "ccs": predict_ccs.copy(),
        "rt": predict_rt.copy(),
        "ms2_desc": ms2_desc.copy(),
        "rt_desc": rt_desc.copy(),
        "ccs_desc": ccs_desc.copy()
}

#Pretrained like another model
results["pretrained"] = {}

for dataset_name, dataset_df in datasets_test.items():

    print(f"Running pretrained on {dataset_name}")

    (predict_ms2,
     predict_ccs,
     predict_rt,
     ms2_desc,
     rt_desc,
     ccs_desc) = pretrained_validation_and_predict(
        precursor_test_df=dataset_df,
        test_fragment_intensity_df=fragment_intensity_df
    )

    results["pretrained"][dataset_name] = {
        "ms2": predict_ms2,
        "ccs": predict_ccs,
        "rt": predict_rt,
        "ms2_desc": ms2_desc,
        "rt_desc": rt_desc,
        "ccs_desc": ccs_desc
    }

#Structure in the training datastes: 
train_precursors={
    "train_80":train_80_tryp,
}

structure_df={}
precursor_repeated_df={}

for name, df in train_precursors.items():
    structure_df[name]=count_KR_charge(df)

for name, df in train_precursors.items():
    precursor_repeated_df[name]=precursor(df)


print("Saving the results in the output folder")
save_results(results,structure_df,precursor_repeated_df, base_folder, fragment_intensity_df)



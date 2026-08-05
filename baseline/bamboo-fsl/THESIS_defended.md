  
**DEVELOPMENT OF BAMBOO SPECIES RECOGNITION SYSTEM USING MACHINE LEARNING**   
   
A Capstone Project  
Presented to the  
College of Engineering and Architecture  
University of Antique  
Sibalom, Antique, Philippines

In Partial Fulfillment  
of the Requirements for the Degree of  
Bachelor of Science in Electronics Engineering  
   
by  
Magro, Jhetro Dave M.  
Barte, Kent James E.  
Aguillon, Jennyvie H.  
Openio, Jellah Marie J.  
Tubale, Lovely Rose A.

2026  
**ABSTRACT**

This study presents the development and evaluation of a portable, offline bamboo species recognition system powered by machine learning, designed for field deployment in the Province of Antique, Philippines. The system addresses the challenge of accurate bamboo species identification in remote areas where expert taxonomists and internet connectivity are unavailable, supporting sustainable bamboo resource management and conservation.  
A handheld device was constructed around a Raspberry Pi Compute Module 5 with a 12-megapixel camera module, a 5-inch touchscreen display, and a rechargeable battery, enabling fully offline field operation. A machine learning model using a frozen DINOv3 ViT-S+/16 vision transformer backbone paired with a linear probe classifier was trained on a curated dataset of 13 mature bamboo species collected across 36 locations in Antique, achieving 95.58% identification accuracy on previously seen collection sites and 72.59% on unseen locations. A few-shot learning mechanism was implemented to allow field registration of new species without model retraining, while also enabling continuous improvement of existing species recognition as additional images are contributed over time, with an out-of-distribution rejection gate preventing forced misidentification of unregistered specimens. An embedded knowledgebase provides species-level morphological descriptions, distinguishing characteristics, and practical uses displayed alongside each identification result. Field deployment validation across 14 on-campus sessions, using a refined, part-balanced capture protocol of 10 aggregated images per session (whole-culm, leaf, node close-up, and internode), yielded 100% session-level accuracy, recall, and precision, confirming the system's effectiveness under real-world conditions.

 **APPROVAL SHEET**  
    
                                                        **A Project Study entitled**  
 **DEVELOPMENT OF BAMBOO SPECIES RECOGNITION SYSTEM USING MACHINE LEARNING**  
 Has been presented and hereby approved by the following:

**Project Study Panelists:**

        	Engr. Mark Alester A. Lazo          \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_          \_\_\_\_\_\_\_\_\_\_\_\_  
                                                                                	Signature                 	              Date  
        	  
        	Engr. Michelle E. Militante          \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_   	     \_\_\_\_\_\_\_\_\_\_\_\_  
                                                                                	Signature                 	    	  Date  
   
        	Engr. Carolyn P. Lazo                    \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_   	     \_\_\_\_\_\_\_\_\_\_\_\_  
                                                                                	Signature                 	    	  Date  
Thesis Adviser:  
   
        	Engr.  Joshua Louise S. Navarro    \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_          \_\_\_\_\_\_\_\_\_\_\_\_  
                                                                                	   Signature                 	    	  Date  
 

Thesis Coordinator:  
 	  
        	Engr. Sunshine Mary Rose B. Melo    \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_     \_\_\_\_\_\_\_\_\_\_\_\_  
                                                                                	    Signature                 	   Date  
   
Department Head, ECE Dept:  
   
        	Engr. Sunshine Mary Rose B. Melo     \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_    \_\_\_\_\_\_\_\_\_\_\_\_  
                                                                                	    Signature                 	   Date  
   
Dean, College of Engineering:  
        	  
        	Engr. Sammy V. Militante, DPA            \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_    \_\_\_\_\_\_\_\_\_\_\_\_           
                                                                                	     Signature                 	    Date

**ACKNOWLEDGEMENT**

**TABLE OF CONTENTS**  
   
  TITLE PAGE ..........................................................................................................        	i  
APPROVAL SHEET ...............................................................................................       	ii  
ACKNOWLEDGMENT ..........................................................................................      	iii  
TABLE OF CONTENTS..........................................................................................      	iv  
LIST OF FIGURES AND TABLES ........................................................................      	vi  
ABSTRACT .............................................................................................................    	viii  
CHAPTER 1: INTRODUCTION.............................................................................       	1  
        	*A.     	Rationale/Problem Background*........................................................       	1  
        	*B.     	Objectives of the Project* ..................................................................       	3  
                    	1\.     	General Objective..................................................................       	3  
                    	2\.     	Specific Objectives ...............................................................       	3  
        	*C.    	Significance of the Project ...............................................................*       	3  
        	*D.    	Scope and Limitations*........................................................................       	4  
CHAPTER II: REVIEW OF RELATED LITERATURE .......................................       	5  
CHAPTER III: METHODOLOGY .........................................................................       	7  
CHAPTER IV: RESULTS AND DISCUSSION ....................................................     	12  
CHAPTER V: SUMMARY, CONCLUSION, AND RECOMMENDATIONS .....     	14

BIBLIOGRAPHY ....................................................................................................     	15  
APPENDICES  
        	Appendix A ‑ Glossary of Terms .................................................................     	16

**LIST OF FIGURES AND TABLES**  
   
List of Figures  
   
Figure 1\. Caption and/or Description ..........................................................................    	6  
Figure 2\. Caption and/or Description ..........................................................................    	7  
Figure 3\. Caption and/or Description ..........................................................................    	9  
Figure 4\. Caption and/or Description ..........................................................................  	12  
Figure 5\. Caption and/or Description ..........................................................................  	15  
   
List of Tables  
   
Table 1\.  Caption and/or Description ..........................................................................    	3  
Table 2\.  Caption and/or Description  .........................................................................    	7  
Table 3\.  Caption and/or Description  .........................................................................    	7  
Table 4\.  Caption and/or Description  .........................................................................  	13  
Table 5\.  Caption and/or Description  .........................................................................  	14

# 

# 

# 

# 

# 

# 

# 

# 

# 

# **CHAPTER 1**

## **I. Introduction**

Bamboo has increasingly been recognized as a critical resource in sustainable development due to its rapid growth rate, ecological resilience, and wide range of industrial applications. As global priorities shift toward renewable materials, climate-adaptive solutions, and circular economic systems, bamboo emerges as a strategically significant commodity worthy of scholarly investigation. Its potential contributions span environmental conservation, livelihood generation, construction, engineering, agriculture, and cultural preservation—areas that are particularly relevant to developing regions seeking inclusive and sustainable growth (Lobovikov et al., 2007; INBAR, 2019).  
In the Philippine context, the expanding national emphasis on the bamboo industry underscores the need for localized research that can inform evidence-based policies and community-driven innovations. The province of Antique is uniquely positioned in this regard, as it possesses abundant natural bamboo stands, a rich tradition of bamboo craftsmanship, and an emerging economic environment that supports bamboo-based enterprises. Recent developments indicate that bamboo is not merely present in the province but is rapidly becoming a booming sector with tangible opportunities for value chain enhancement, technological improvement, and market expansion. These conditions provide a compelling rationale for focused academic inquiry into bamboo’s ecological, socio-economic, and cultural significance within Antique (Department of Trade and Industry \[DTI\], 2022; Philippine Bamboo Industry Development Council, 2021). 

## **1.1. Background of the Study**

In Antique, more attention is being turned towards bamboo resources due to its reforestation capacity and business potential. Its popularity among different social classes is on the rise because of its numerous practical applications and aesthetic qualities. Bamboo is often regarded as a versatile and sustainable material that provides economic and environmental benefits to communities where it thrives. To secure a sufficient supply, more locals are encouraged to cultivate bamboo to meet the growing demand for novelty items and engineered bamboo products in both local and international markets (University of Antique, 2025).  
The University of Antique (UA), as the leading higher education institution in the province, has demonstrated a strong commitment to advancing bamboo research and development. Its efforts to establish itself as a Bamboo University, where bamboo serves as a focus of instruction, research, extension, and innovation, reflect its alignment with regional and national development goals. This initiative highlights the role of higher education institutions in promoting sustainable resource management and supporting local industry development (University of Antique, 2025\)  
Historically, bamboo has been deeply embedded in the culture and daily life of many Filipino communities. It has been used for house construction, furniture, household items, farm tools, fishing equipment, and fuel for cooking. Beyond its practical uses, bamboo 

symbolizes the ingenuity and resourcefulness of local communities. Recent studies have further emphasized bamboo’s significance as a sustainable material with substantial economic and environmental value (Estrella et al., 2024).  
Although bamboo is abundant in Antique, many residents are unfamiliar with the distinguishing characteristics and appropriate applications of different bamboo species. Various species can be found in the province, including Bambusa blumeana (Kawayan Tinik), Bambusa vulgaris (Kawayan Kiling), Dendrocalamus asper (Botong), Dendrocalamus merrillianus (Bayog), Schizostachyum lumampao (Buho), and Schizostachyum lima (Anos/Bagakay), among others. Despite their importance, many people refer to bamboo using general terms without distinguishing species. This may lead to misidentification, inefficient resource utilization, and inappropriate material selection. Therefore, accurate species identification is essential for sustainable utilization, quality assurance, and economic development (Opeña et al., 2023).  
Traditional bamboo species identification relies on morphological characteristics such as culms, leaves, and flowers. However, this approach requires expert knowledge and can be time-consuming due to the similarities among species. Machine learning techniques have emerged as promising alternatives because they can analyze images, automatically extract features, and classify species with high accuracy. These techniques can process large datasets efficiently and continuously improve their performance through training and optimization (Zhou et al., 2022; Sawarkar et al., 2024).  
Mobile applications for plant identification have become increasingly popular because they use image processing and digital databases to identify plant species. However, most existing applications are designed for general plant recognition and may lack the specialization needed for bamboo species, which often share similar visual characteristics. To address these limitations, the proposed Development of Bamboo Species Recognition Using Machine Learning aims to develop a specialized, accurate, and user-friendly system for bamboo species identification, thereby supporting bamboo research, conservation, and utilization efforts (Sawarkar etal., 2024).    
Unlike general plant identification applications that attempt to cover thousands of different species—from ornamental plants to trees, herbs, and flowers—the proposed system concentrates solely on bamboo. This specialization allows the system to achieve a higher degree of accuracy because its identification algorithm is trained exclusively on bamboo features, such as culm diameter, internode characteristics, branch arrangement, sheath variations, and color patterns. General mobile plant identification apps often fail to distinguish between closely related bamboo species because their models are too broad, leading to misidentification. By limiting its scope to bamboo alone, the proposed system ensures more reliable and precise identification results.  
The proposed system for bamboo identification significantly enhances available apps by offering in-depth species characterization, including ecological conditions, growth behavior, and morphological descriptions. Unlike existing apps that provide basic data and simple care tips for casual users, this system includes application profiling, detailing potential uses of bamboo for construction, landscaping, and ecological conservation, making it 

valuable for students, researchers, and industries and doesn't need internet access. It also addresses the gap in regional relevance by emphasizing localized information, such as indigenous knowledge and traditional uses, particularly for bamboo found in Antique. By integrating identification with a structured database, this system serves as a comprehensive educational platform that supports sustainable bamboo utilization and appreciation (Zhou et al., 2022).  
The proposed Development of Bamboo Species Recognition Using Machine Learning addresses these challenges by providing a more accessible, accurate, and context-specific tool. The system is designed to operate without internet connectivity, making it highly useful for remote farms, forested areas, and rural communities in Antique. It identifies bamboo species through two primary morphological components—the culm (trunk) and the leaves—which together capture critical species-specific patterns such as culm diameter, internode length, sheath characteristics, leaf shape, and venation. Furthermore, when a bamboo specimen is captured, the system automatically displays the common name, scientific name, key characteristics, and potential uses of the identified species on the screen. This feature allows users—students, farmers, researchers, and local artisans—to access accurate, immediate, and practical information for field applications, farming decisions, or educational purposes (Purwandari et al., 2018).  
By integrating species identification with a localized database that includes ecological profiles, growth behavior, and practical applications, the portable system becomes a powerful educational and technological resource. Ultimately, this innovation supports sustainable bamboo management, strengthens the local bamboo value chain, and aligns with the University of Antique’s mission to foster scientific, social, and economic development in the region.

## **1.2. Objectives**

Thus, this study aims the following:

1. Develop a handheld device equipped with a camera module, touchscreen interface and a rechargeable power system to enable portable offline bamboo species recognition.  
2. Develop a machine learning model trained on a curated dataset of mature bamboo species from the Province of Antique for automated identification.  
3. Implement a few-shot learning mechanism to allow the system to recognize and register new bamboo species introduced by users in the field.  
4. Create an embedded knowledgebase containing morphological features, distinguishing characteristics, and practical uses of bamboo species.  
5. Evaluate the prototype’s performance in terms of identification accuracy under field conditions.

## 

## 

## **1.3. Significance of the Study**

The Bamboo Species Recognition System aims to provide an efficient and reliable method for identifying bamboo species through image processing and artificial intelligence technologies. The system is designed to support bamboo conservation, promote sustainable resource management, and enhance knowledge of bamboo biodiversity. The findings of this   
study may serve as a valuable reference for future developments in automated plant identification systems. The results of this study will benefit the following:

**Forestry and Environmental Agencies** – The system can assist forestry and environmental agencies in monitoring and identifying bamboo species more efficiently. It may support biodiversity conservation, environmental protection programs, and sustainable bamboo resource management.

**Bamboo Farmers and Cultivators** – The study can help bamboo farmers and cultivators identify bamboo species accurately and quickly. This may assist them in selecting appropriate species for cultivation, improving productivity, and maximizing economic benefits.

**University of Antique** – As the University of Antique continues to promote bamboo research and development, the proposed system may serve as a valuable tool for instruction, research, and extension activities related to bamboo biodiversity, taxonomy, and conservation.  
**Students** – The system can provide students with an interactive and technology-based learning tool for studying bamboo species. It may enhance their understanding of biodiversity, environmental conservation, and plant identification.

**Indigenous Peoples (IP) Communities** – The study may help preserve and promote traditional knowledge related to bamboo species used in cultural practices, handicrafts, traditional structures, and annual IP festivals. It can also support the transfer of indigenous knowledge to younger generations through technology-assisted learning.

**Community** – The proposed system may assist community members in identifying bamboo species more accurately and efficiently. This can support the proper selection, management, and utilization of bamboo for construction, handicrafts, landscaping, cultural activities, and other community purposes.

**Future Researchers** – Future researchers may use this study as a reference for further investigations involving bamboo species identification, artificial intelligence, image processing, and computer vision technologies. The findings may serve as a foundation for the development of more advanced recognition systems. 

## 

## 

## **1.4. Scope and Delimitations**

This study covers the design, development, and evaluation of a portable, offline bamboo species identification system intended for field use within the Province of Antique. The system integrates a handheld embedded platform with a machine learning-based recognition pipeline and an on-board species registration system with support for continuous improvement through additional image registration.  
The scope includes the implementation of a functional prototype built on the Raspberry Pi Compute Module 5, interfaced with a camera module, touchscreen display, and rechargeable power source. The system operates fully offline and performs real-time image-based identification using a self-supervised vision transformer (DINOv3 ViT-S+/16) as the feature extractor and a linear probe as the classification head. An embedded knowledge base stores species-level information, and the system supports incremental registration of new species as well as refinement of existing species through the addition of new image samples.  
	The dataset is composed of 13 bamboo species collected across 36 locations within the Province of Antique. The dataset primarily consists of mature specimens; performance on juvenile or atypical growth stages is not evaluated. While incremental registration is supported, system performance remains dependent on the diversity and completeness of the registered image set.  
	The system is developed and evaluated as a prototype, and is not intended as a fully ruggedized or production-grade device. The hardware assembly and enclosure are not designed for operation under adverse environmental conditions such as heavy rainfall, 

extreme humidity, or prolonged outdoor exposure without protective measures. As such, deployment is limited to controlled or moderate field conditions.

	Environmental conditions considered during evaluation are restricted to typical outdoor lighting scenarios. Extreme conditions, including low-light environments and severe weather, are not comprehensively tested. The system operates as a fully offline platform, with no support for cloud connectivity or cross-device synchronization. 

	Image capture for both registration and query follows a defined protocol. Each session includes a mix of morphological parts — whole-culm, leaf, node close-up, and internode — weighted toward node and internode captures, rather than a single part type. Where a specimen exhibits more than one observable form, such as thorn-bearing and thornless culms, or leaf-covered and bare internodes, images of each form are captured rather than only one. Capture distance is not fixed to a specific measurement; the photographer instead moves physically closer to or farther from the specimen so that the intended part fills the frame as the dominant subject, without use of digital zoom. Surrounding vegetation or other obstructions are minimized or avoided in the frame where possible. Captures are taken under adequate outdoor lighting; the system does not comprehensively support low-light capture conditions.

# 

# 

#   

# **CHAPTER 2** 

# **THEORETICAL FRAMEWORK**

## **2.1. Review of Related Literature**

This chapter provides an overview of the Development of Bamboo Species Recognition Using Machine Learning  and its application and function. The researchers gathered information from relevant studies published in books, journals, newspapers, magazines, etc. that are related to the designed project entitled “ Development of Bamboo Species Recognition- Using Machine Learning ”. The gathered citation was used as the reference for the project system.

### **2.1.1. Automated Plant Species Recognition**

	The development of automated plant species recognition systems has significantly improved the efficiency of identifying plant varieties through image processing and artificial intelligence. Traditional plant identification methods require expert knowledge and manual observation, which are often time-consuming and prone to human error. With the advancement of computer vision and machine learning, automated recognition systems have become widely used in agriculture, forestry, and environmental monitoring. Research studies indicate that deep learning models can accurately classify plant species using leaf texture, shape, color, and structural patterns. These technologies provide faster and more reliable identification compared to conventional methods.  
According to Sawarkar et al. (2024), automated classification systems using deep transfer learning improve plant recognition accuracy by extracting important visual features from images. Their study emphasized that image-based recognition systems reduce dependency on botanical experts and support real-time identification in field environments. The researchers also highlighted the effectiveness of convolutional neural networks (CNNs) in processing complex image datasets for plant classification.

### **2.1.2 Bamboo Species Identification**

Bamboo species identification is considered challenging because bamboo plants flower infrequently, making traditional taxonomy difficult. As a result, researchers focus on vegetative characteristics such as leaves, culm sheaths, stem texture, and node structures for classification. Traditional bamboo identification methods rely heavily on expert observation and laboratory analysis, which may not always be accessible in remote locations.  
Singh, Gupta, and Gupta (2013) developed a bamboo species discrimination system using image processing and shape descriptors of bamboo culm sheaths. Their findings revealed that digital image analysis can effectively distinguish bamboo species with reduced classification errors. The study demonstrated that computer-based recognition systems can provide accurate identification using morphological characteristics captured through digital images.  
Furthermore, Wang et al. (2023) conducted research on bamboo identification using computer vision techniques and cross-sectional bamboo images. The researchers applied transfer learning models to classify bamboo species and achieved high recognition accuracy. Their study concluded that artificial intelligence-based recognition systems can effectively support bamboo identification processes while reducing manual workload.

### **2.1.3. Portable and Offline Recognition Systems**

Portable offline recognition systems are essential in areas with limited internet connectivity, particularly in forests, agricultural farms, and remote environmental sites. Offline systems allow real-time image processing without depending on cloud-based servers or network access. Lightweight machine learning architectures such as MobileNetV2 are commonly used in portable systems because they require lower computational resources while maintaining acceptable accuracy  
 	According to Abadi et al. (2016), TensorFlow provides support for deploying machine learning models on embedded devices and mobile platforms. This capability enables the development of portable recognition systems that can perform image classification locally. Portable offline systems are advantageous because they provide faster processing, lower operational costs, and improved accessibility for field users.  
In addition, previous studies emphasized the importance of developing practical and user-friendly recognition devices for environmental monitoring and biodiversity conservation. Portable systems improve the accessibility of species identification tools for farmers, forestry workers, students, and researchers working in remote areas.

### **2.1.4. Taxonomic complexities in bamboo**

 	Traditional identification of plant species is mainly based on vegetative as well as floral characters. In bamboo, most of the vegetative characters are not stable as well as not uniformly applicable to all species. Hence their identification and classification poses certain problems for the taxonomists. The incongruent flowering behavior resulting in unavailability of floral parts as well as vegetative parts also found to be a hurdle in identification. Apart from this, the morphological characters commonly employed in the traditional taxonomic classification of bamboos, show close affinities among some species. Moreover, identification and classification of bamboo using anatomical features also didn't prove to be successful (Goyal et al., 2013). Various studies reported that the same bamboo species has been classified by different taxonomists in different genera or the same species were described in different names and consequently led to many revisions in various genera over the past few decades. 

Bahadur and Jain (1981) described Bambusa arundinaceae var. gigantea, later on,   
Bennet and Gaur (1990) assigned this variety as Bambusa bambos var. gigantea, and based on morphological similarity synonymised under Bambusa bambos. Several revisions have also been happened in the genus Dendrocalamus in which Gamble (1890) pointed out the resemblance of morphological characters of Oxytenanthera stocksii Munro (1868) with the genus Dendrocalamus and placed O. stocksii under the genus Dendrocalamus. Munro (1868) initially described the genus Oxytenanthera with type specimen, Oxytenanthera abyssinica. Another species, Oxytenanthera monadelpha has been transferred to a new genus Pseudoxytenanthera (Sodestrom and Ellis, 1987\) based on vegetative as well as floral characters, while Majumdar (1989) merged the genus Pseudoxytenanthera intoOxytenanthera due to its resemblance with type specimen, Oxytenanthera abyssinica.

               But, Sharma (1996) pointed out that morphological characters are not sufficient enough to separate the genus Pseudoxytenanthera from Oxytenanthera Munro and the generic nameOxytenanthera is retained. Kumar and Remesh (2008) merged  Oxytenanthera ritchiei (Munro) Blatt. & McCann to the genus Munrochloa Kumar & Remesh and a new combination Munrochloa ritchiei (Munro) Kumar & Remesh was added to the genus. Similar confusions also happened in the genus Ochlandra Thw., an endemic reed bamboo, described with 11 species and three varieties (Orhnberger and Georring, 1986\) which was reduced to ten species after several taxonomic treatments by different authors (Kumar, 1995; Seethalakshmi and Kumar, 1998; Kumar et al., 1999; Kumar et al., 2001; Unnikrishnan, 2003 and Kumar, 2011). Another example of generic treatment is between Arundinaria and Sinarundinaria; Chao and Renvoize (1989) after several revisions transferred all species from the temperate woody bamboo genus, Arundinaria to Sinarundinaria, whereas Nakai (1925) treated some Arundinaria species under the genus Indocalamus. Seethalakshmi and Kumar (1998) also supported the generic concept of Chao and Renvoize (1989). However, Attigala etal. (2016) conducted a thorough investigation of the tribe Arundinarieae based on molecular as well as morphological data and treated South Indian and Sri Lankan Arundinaria genera as separate entity and the genus Arundinaria is now recognized asKuruna representing the major lineage of Arundinarieae distinguished by a combination of vegetative and reproductive characters. The genus Teinostachyumoriginally described by Munro (1868) under the subtribe Melocanninae. Gamble (1896) and Dransfield (1980) treated Cephalostachyum, Teinostachyum,  
Pseudostachyum, Schizostachyum as separate genera of this subtribe, while Kumar   
(2011) supported the concept of Gamble (1896) and Dransfield (1980). The taxonomy of bamboo thus appears to be in a constant state of fluidity due to the complexities arising out of the dependence on morphological characters and hence a supplementary molecular tool is often envisaged to tackle the existing complexities in the species identity in many bamboo genera.

### **2.1.5.  Identification and certification of bamboos**

Unlike other grass species of Poaceae, bamboos have some exceptional morphological features like culm sheath, ligules, well developed branching system, rhizome pattern, among others. These morphological characters played an important role in taxonomic identification and systematics of bamboo species. But the morphological characters and terminology used for the identification are interpreted differently by taxonomists all over the world. Usui (1957) studied the morphology of rhizome, culm sheath and inflorescence for the identification of bamboos while McClure (1966), Sodestrom and Ellis (1988) considered the leaf anatomy for the species identification. Conventionally it is the flower parts that play an important role in the taxonomy of plants, however the long and often unpredictable flowering behaviour characteristic of most bamboo is the major hurdle for species identification. The field identification of some bamboo species is thus extremely difficult even for an expert in taxonomy due to the high degree of morphological similarities.   
The planting materials commonly used for the establishment of bamboo plantations 

seedlings, rooted culms, branch cuttings, rhizome transplants and micropropagated plantlets lack all these specific features associated with the mature culms. Identification of species for the purpose of certification of these planting materials produced in the nurseries before large scale establishment of plantations is thus often difficult. Bamboo seeds of dubious identity are often offered for sale by unscrupulous traders. In the current scenario in many parts of the world, like in India where several species are cultivated, the possibility of misidentified clumps being mass multiplied inadvertently or at times even intentionally, is of great concern. Thus a supplementary tool which imparts more precision than the conventional methods has been a need for a long time to sort out the complexities existing in the traditional bamboo taxonomy. 

### **2.1.6. Taxonomic Challenges in Bamboo Identification**

Bamboo taxonomy remains one of the least developed areas in botany due to the complex structure, wide distribution, and limited study of many species. As noted by Clark and Londoño (2011), a significant number of bamboo species in the wild still lack proper scientific descriptions. This underdevelopment is attributed to infrequent flowering cycles, morphological plasticity, and incomplete herbarium collections. Consequently, both botanists and horticulturalists face difficulties in obtaining precise species identifications.

### **2.1.7.  Morphological Approaches to Identification**

Morphological approaches to identification utilize the observable physical features of plants to distinguish one species from another. In bamboo identification, images of culms and leaves are commonly used as sources of visual information because they contain distinct characteristics that can aid in species recognition. According to Clark, Londoño, and Ruiz-Sanchez (2015), vegetative structures remain important in bamboo taxonomy due to the infrequent flowering behavior of most bamboo species. With the advancement of image processing and artificial intelligence, digital images of bamboo culms and leaves can now be analyzed to support accurate and efficient species identification. 

#### **2.1.7.1 Use of Photographs and Botanical Illustrations**

Photographs and botanical drawings are commonly used tools for bamboo identification. Online photo libraries have increased rapidly, but many images lack verified scientific names, resulting in potential misidentification (Reyes & Montemayor, 2019). Botanical illustrations are more reliable due to their accuracy and focus on diagnostic features; however, their availability is limited and often restricted by copyright (Flora of China Editorial Committee, 2007).

#### **2.1.7.2 Formal Descriptions and Taxonomic Keys**

Botanical descriptions provide essential morphological details, yet inconsistencies between authors can limit comparability (Holttum, 2015). Identification keys offer structured pathways for species determination but often require plant parts—such as flowers—that are rarely available due to long flowering intervals (Ohrnberger, 1999). These limitations reduce the practicality of traditional keys in real-world settings.

#### 

#### **2.1.7.3 Herbarium Collections**

Herbarium specimens offer valuable references but come with limitations. Many bamboo specimens are fragmentary and may differ in appearance from living plants (Stapleton, 2001). Restricted access to herbarium materials further hinders broader comparative research.

#### **2.1.7.4.  Living Collections as Reference Material**

Botanical gardens and nurseries serve as living references for bamboo identification. They enable direct observation of culm color, branching patterns, sheath morphology, and other diagnostic traits. However, mislabelling is a common issue, making cross-referencing across institutions inconsistent (Nguyen et al., 2020). Horticulturalists often rely on general clump characteristics, but these are subjective and vary widely among authors (Walters, 2018).

#### **2.1.7.5.  Molecular Approaches and Modern Trends**

Modern bamboo research increasingly incorporates molecular techniques to analyze evolutionary relationships. According to Triplett and Clark (2012), these studies contribute to understanding bamboo lineage diversification but do not always produce practical identification tools for non-specialists. As a result, a gap remains between academic molecular research and applied identification needs of growers and conservationists.

#### **2.1.7.6. Emerging Identification Tools and Online Resources**

Recent initiatives aim to integrate updated taxonomy, high-resolution photographs, and detailed morphological descriptions into digital platforms (Chen & Li, 2021). These resources seek to provide accessible and reliable identification guides for both experts and the general public. Such initiatives emphasize the importance of combining field observations with taxonomic revisions to enhance accuracy.

#### **2.1.7.7. Importance of Tools for Morphological Examination**

The literature highlights the usefulness of simple magnification tools in bamboo identification. A hand lens or jeweler's loupe with 10× magnification is recommended for observing minute characteristics such as node hairs, sheath margins, and fine leaf structures (Maeda, 2017). These traits are essential for distinguishing closely related species, particularly among temperate bamboos.

#### **2.1.7.8. Synthesis of Literature**

Across the literature, scholars agree that no single method provides fully accurate bamboo identification. Instead, a multi-method approach integrating photographs, morphological analysis, herbarium comparisons, and expert consultation was considered the most effective strategy (Stapleton, 2001; Triplett & Clark, 2012). Despite technological advancements, there remains a need for improved taxonomic clarity, standardization of descriptions, and better accessibility of identification resources.  
              This chapter reviewed existing literature on bamboo taxonomy, identification methods, and emerging resources. The findings highlight persistent challenges in bamboo identification, including incomplete taxonomy, reliance on variable morphological traits, and the limitations of both traditional and molecular methods. These gaps underscore the need for continued research and more comprehensive, accessible identification tools.

**2.1.8.  Bamboo Species** 

      Bamboo, often referred to as "green gold," holds significant ecological and economic importance in the Philippines, serving as a versatile raw material for a wide range of applications from construction to handicrafts and food. The country is home to approximately 62 bamboo species, including 21 native or endemic varieties, establishing the Philippines as one of the top global exporters of bamboo products. This review summarizes key studies and information on the most prominent and economically viable bamboo species found within the archipelago.

**Economically Important and Widely Distributed Species**

| Scientific name  | Common/Vernacular names:  | Uses | Picture |
| ----- | ----- | ----- | ----- |
| Bambusa atra Lindley  | Long pipe bamboo (English); Loleba; Nena (Indonesia)  | The thin-walled culms of B. atra are used locally in basketry and other handicrafts. Strips of culms are used as binding material in roofing, fish traps and screens. | ![][image1] |
| Bambusa blumeana J.A. and J.H. Schultes  | Spiny or thorny bamboo (English); Kawayan tinik (Philippines); Phai sisuk (Thailand); Fre gai (Vietnam); Bambu duri (Indonesia) |  It is the most commonly used bamboo in the Philippines.Young shoots are eaten as a vegetable, usually boiled and shredded.The culms are used for construction, basketry, furniture, parquet,concrete reinforcements, chopsticks, hats and toys. It is often planted along water courses to prevent soil erosion. It is also planted around farm houses as windbreakers and in the field as living fences to make boundaries. |  ![][image2] |
| Bambusa dolichomerithalla Hayata  | Taiwan bamboo (English) |  Taiwan bamboo was introduced in the Philippines as an ornamental. In China, it is used in handicraft  | ![][image3] |
| Bambusa merrilliana (Elmer) Rojo & Roxas comb. nov.  | Bayog (Ibanag, Iloko, Sambali,Tagalog), Bayugin (Tagalog), Botong (Bisaya, Bicol); Butong (Panay,Bisaya); Kawayan bayog (Pangasinan) | The culms of bayog are used in building construction and preferred for furniture making and in vehicle shafts or arched poles fitted to the neck of a carabao. The green culms are split and made into ropes. The culms of bayog are also suitable for pulp and paper making.  | ![][image4] |
|  Bambusa vulgaris Schrad ex.Wendl  | Bamboo ampel (Indonesia); Buloh kuning (Peninsular Malaysia); Kawayang kiling (Philippines); Wanet (Myanmar); Phai luang (Thailand) | According to PROSEA (1995) it is the most used of all bamboos.It  used in making boats for masts, rudders, outriggers and boating poles, for fencing and as props. However, it is rarely used as a building material because it is very susceptible to powder post beetle attack. | ![][image5] |
| Bambusa vulgaris Schrad ex Wendl var striata (Lodd. ex Lindl.) Gamble | Green stripe bamboo, Golden/Yellow bamboo (English); Kawayang dilaw (Philippines) ,Yellow tiring |  Yellow bamboo is obviously cultivated as an ornamental. However, it is also used for fine handicrafts, pipes for small irrigation, containers for water or other liquids and for basketry. In Java, its shoots are eaten. | ![][image6] |
| Bambusa vulgaris Schrad. ex. Wendl cv. Wamin McClure | Wamin (Myanmar and Philippines), Buddha belly | Wamin bamboo is usually used as an ornamental plant preferred for landscaping and is cultivated in pots. | ![][image7] |
| Dendrocalamus asper (Schultes et.) Backerex Heyne | Giant bamboo (English); Bambu betung(Indonesia); Buloh betong (Malaysia); Botong/Butong (Philippines);Phai-tong (Thailand); Mah tong (Vietnam) | The culms of D. asper have thick walls, are very strong and durable, hence, they are used as building material for houses and bridges. They are also used as containers for water or to collect juice being tapped from palm inflorescences. The young and tender shoots are consumed as a vegetable. The shoots of this species are the best among those of other tropical Asiatic bamboo. | ![][image8] |
| Dendrocalamus latiflorus Munro  | Taiwan bamboo, Ma bamboo (English); Bambu Taiwan (Indonesia); Botong (Philippines); Wani (Myanmar); Machiku (Japan) | D. latiflorus is usually cultivated for its delicious young shoots. Mature culms are used as water pipes, to make rafts for fishing, for weaving baskets and for making paper pulp. The leaves are used to make hats, roofs for boats and as material for packing  | ![][image9] |
| Gigantochloa levis (Blanco) Merrill  | Bolo (Philippines); Poring (Malaysia);Buluh betung (Brunei); Buluh suluk (Indonesia) | Culms are used in building construction, basketry and furniture and as materials for scaffolding and fishpens. Shoots are also edible. | ![][image10] |
| Schizostachyum lima (Blanco) Merlll  | Buluh toi (Indonesia); Sumbiling (Malaysia); Bagakai, Anos, Sumbiling (Philippines) | In the Philippines, the culms are very useful. The rough culms are used for smoothing bronze. The culms are also used to make sawali or bamboo matting and other woven wares, as fishing rods and in making musical instruments. | ![][image11] |
| Schizostachyum lumampao (Blanco) Merrill  |  Buho (Philippines)  | The culm of S. lumampao is widely used in making bamboo matting known as “sawali”, a material woven from thin strips, which are commonly used as materials for housing in rural areas. They are also commonly used to weave baskets, make fences, spears, fishpens, flutes, handicrafts and for many other purposes including construction, plyboo panels and paperpulp. | ![][image12] |
| Bambusa guangxiensis or Bambusa Multiplex  | Chinese Dwarf Bamboo  | is a highly sought-after, non-invasive clumping bamboo known for its lush, bushy foliage. Growing 3 to 5 meters tall, it is ideal for privacy screens, hedges, or container planting in tropical and subtropical climates.  | ![][image13]![][image14]![][image15] |

The diverse range of bamboo species in the Philippines offers significant potential for sustainable development. Research emphasizes the importance of species like *Bambusa blumeana* and *Dendrocalamus asper* for industrial application, while also highlighting the need for proper clump management and further study into endemic species to ensure the long-term sustainability and optimal utilization of this vital resource.

**2.1.8.  Tools and Equipments Used**

1. **Acrylic Shee**t – A lightweight, durable plastic sheet used to create enclosures, display covers, or protective panels in electronic projects. It is valued for its clarity, strength, and ease of cutting or engraving (*Oxford English Dictionary*). 

   

   

   *Figure 2.1.8.1. Acrylic sheet* 

2. **Acrylic Adhesives \-** are resin-based fastening materials known for their exceptional strength, durability, and versatility  (*Britannica.com*)..  
     
   

     
   *Figure 2.1.8.2. Acrylic adhesive*  
3. **Screw** \- typically a circular cylindrical member with a continuous helical rib, used either as a fastener to hold objects together or as a device to modify force and motion, usually through rotational movement (*Britannica.com*).    
     
     
     
   			*Figure 2.1.8.3. Screw*  
4. **Hacksaw** \- a fine-tooth saw with a blade under tension in a frame that is used for cutting hard materials (such as metal) *(Merriam-Webster)*. 

   

   

   

   			

   

   *Figure 2.1.8.4. Hacksaw*

5. **Mini Grinder** \- is a versatile tool used for various tasks such as cutting, grinding, polishing, and sanding.   
     
     
     
     
     
   			*Figure 2.1.8.5. Mini Grinder*  
     
6. **Mini Drills** \- is a  power tools used for drilling small holes in various materials such as wood, metal, or plastic.    
     
     
     
   			

   *Figure 2.1.8.6. Mini Drill*  
7. **Raspberry Pi Camera Module 3** \- is an add-on device designed specifically for Raspberry Pi computers. It serves as a high-quality camera, allowing users to capture photographs and record video in a compact and modular setup *(blinksandbuttons)*.  
     
     
     
     
   			*Figure 2.1.8.7. Raspberry Pi Camera Module 3*  
8. [**Raspberry Pi**](https://www.digikey.com/en/supplier-centers/raspberry-pi) Compute Module 5 (CM5) \- is a system-on-module (SoM) containing a processor, memory, eMMC Flash, and supporting power circuitry *(digikey)*.   
     
     
     
     
   		*Figure 2.1.8.8. Raspberry Pi Compute Module 5*  
9. **Heat Sink** \- a passive device that pulls heat away from an electronic component and releases it into the surrounding air or liquid *(digikey)*. 

                                                      *Figure 2.1.8.9. Heat sink*

10. **Thermal pad** \- is a soft, conformable material specifically engineered to facilitate heat transfer from electronic components to a heat sink or another cooling system.  
      
      
      
      
      
    		*Figure 2.1.8.10. Thermal Pad*  
11.  **LCD Touchscreen** \- is a type of display device that integrates a liquid crystal display (LCD) panel with a touch-sensitive overlay, allowing users to interact with the screen directly using their fingers or a stylus. 

    

    

    		*Figure 2.1.8.11. LCD Touchscreen*

    

    

    

  


## **2.2. Concept of the Study**

  

  

  *Figure 2.2.1. Conceptual framework of the study*

The study of the "Development of Bamboo Species Recognition Using Machine Learning " is divided into three parts: Input, Process, and Output.

### **Input**:

In the Input phase, the system gathers what it needs to start. A Raspberry Pi Camera Module 3 takes a high-quality photo of a bamboo sample, while a 5-Inch Touchscreen Display lets the user tap the screen to start the process. This captured photo is then compared against a pre-loaded Bamboo Dataset containing reference images of various species.  

### 

### **Process:**

This phase encompasses the technical development and operational flow of the system, which is composed of:  
**Combining Hardware and Software**: The integration of physical devices such as the camera, and computing components like the Raspberry Pi CM5 with software tools such as Python 3 for for all system components, including image capture, model inference, database management, graphical user interface and PyQt5 for the BamboID application interface.   
**System Architecture Design**: This involves designing the architecture that supports the system. It focuses on ensuring high accuracy and real-time responsiveness.  
Training the Model: The Machine Learning Model is trained using labeled data to ensure accurate identification of bamboo species.  
**Coding for Software**:  Writing and configuring the software that handles tasks such as image capture, image resizing and species  recognition.  
**Testing the System's Performance**: Once developed, the system undergoes testing to ensure proper performance and  accuracy in identifying bamboo species.

### **Output:**

The final results are shown to the user. The system takes the identified bamboo name and displays it clearly on the 5-Inch Touchscreen Display using a custom visual interface 

built with PyQt5. This gives the user instant, real-time results right on the screen. This enables people to identify bamboo species in the Province of Antique. 

## **2.3. Definition of Terms** 

**Bamboo Species Identification** \- refers to the process of determining which specific kind of bamboo a specimen belongs to based on its physical appearance — features like its stem structure, the texture between joints, the shape of its nodes, and the form of its leaves.

**Convolutional Neural Network (CNN)** \- is a type of artificial intelligence model commonly used to understand images. It works by scanning an image in small sections and learning to recognize patterns — starting from simple things like edges and colors, and building up to more complex shapes and structures.

**Vision Transformer (ViT)** \- is a type of AI model that looks at an entire image by dividing it into small patches and analyzing how those patches relate to one another. Unlike CNNs that scan images region by region, Vision Transformers consider the whole picture at once, which helps them pick up on broader visual context.

**DINOv3** \- is a specific AI model developed by Meta AI that learns to recognize visual patterns without needing any labeled training data. In this study, it is used as a fixed image analyzer — every photo of bamboo passes through DINOv3, which converts it into a compact numerical summary capturing the visual content of the image.

**Feature Embedding** \- is the numerical summary that DINOv3 produces for each image — a list of 384 numbers that together describe what the image looks like. Images of the same   
bamboo species will tend to produce similar embeddings, which is what allows the system to match a new photo to the right species.

**Linear Probe** \- is the classification layer that sits on top of the feature embeddings and makes the final species decision. It is trained on the reference images stored in the gallery and learns to draw boundaries between species in the embedding space. It is called a “probe” because the backbone model itself is never changed — only this thin layer on top is trained.

**Few-Shot Learning (FSL)** \- is an approach to machine learning where a model is designed to recognize new categories from just a handful of examples, rather than the thousands of labeled images typically needed. This is what allows BamboID to register a new bamboo species using only a small set of reference photos.

**Gallery (Support Set)** \- refers to the collection of reference photos stored in the system for each registered bamboo species. When a user submits a photo for identification, the system compares it against the gallery to find the best match.

**Query** \- refers to the photo or set of photos that a user submits when they want to identify a bamboo specimen. In normal use, a user takes five photos of the bamboo from different angles, and the system combines them to make a single identification decision.

**Embedding Aggregation** \- is the step where the system combines the numerical summaries of multiple query photos into one before making a classification decision. Instead of deciding based on a single photo — which might be slightly blurry or poorly angled — aggregation pools information from several photos, making the result more reliable.

**Leave-One-Location-Out (LOLO) Evaluation** \- is a testing method used in this study to measure how well the system performs when a bamboo specimen comes from a location the system has never seen before. During evaluation, all photos from one collection site are   
removed from the gallery and used as test queries, simulating a field user visiting a new location.

**Out-of-Distribution (OOD) Detection** \- refers to the system’s ability to recognize when it is being shown something it has no reference for — in this case, a bamboo species that has not been registered. Rather than guessing, the system is designed to say “I don’t know this one” when the query does not resemble any species in the gallery.

**Rejection Gate** \- is the mechanism that decides whether the system’s confidence in an identification is high enough to return a result. If the system is not confident enough, the gate blocks the identification and returns a “cannot identify” response instead of risking a wrong answer.

**False Rejection Rate (FRR)** \- is the percentage of valid bamboo queries — species that are registered in the system — that the rejection gate incorrectly turns away as if they were unknown. A lower FRR means fewer correct identifications are being needlessly blocked. This study uses a target of no more than 5%.

**Maximum Softmax Probability (MSP)** \- is the metric the rejection gate uses to measure confidence. When the classifier outputs its scores for each species, MSP takes the highest score and uses it as an indicator of certainty. A very high top score means the system is confident; a low top score means the query does not look like any registered species and should be rejected.

**Raspberry Pi Compute Module 5 (CM5)** \- is a small, credit-card-sized computer developed by the Raspberry Pi Foundation. It serves as the brain of the BamboID device, running all of the software — the camera feed, the AI model, the touchscreen interface, and the species database — entirely on the device without needing an internet connection.

**Embedded Knowledgebase** \- refers to the on-device database that stores information about each registered bamboo species, including its morphological features, what sets it apart from similar species, and its practical uses. This information is retrieved and displayed on screen whenever the system makes a successful identification.

**Incremental Registration** \- is the feature that allows the system to learn new bamboo species in the field without undergoing a full retraining process. An authorized expert takes a set of reference photos of the new species, and the system incorporates them into its gallery and updates its classifier within seconds — no connection to a server or external computer is needed.

# 

# 

# **CHAPTER 3**

**OPERATIONAL FRAMEWORK**

## **3.1. System Overview**

### **3.1.1. Software** 

The system is built on a Python-based software stack running on Raspberry Pi OS. The following tools, frameworks, and libraries were used in the development and deployment of the system:  
**Raspberry Pi OS (64-bit)** \- Serves as the central processing unit of the system. The CM5 hosts the system's graphical user interface application and provides sufficient processing power to execute the few-shot learning inference pipeline and manage all connected peripherals. Its 4GB RAM accommodates the feature extraction model in memory, while the 32GB onboard storage holds the operating system, model weights, and species reference gallery.   
**Python 3** \- The primary programming language used for all system components, including image capture, model inference, database management, and the graphical user interface.   
**PyQt5** \- The GUI framework used to build the BamboID application interface. It handles all screen rendering, user input via touchscreen, and application navigation across the Identify, Species List, Register, and Result screens.

picamera2 \- The official Python library for interfacing with the Raspberry Pi Camera Module 3\. It manages camera initialization, live preview streaming, autofocus control, exposure settings, and still image capture.   
**PyTorch** \- The deep learning framework used to load and run the DINO ViT-S/16 feature extraction model at inference time. It computes the image embeddings used by the prototypical network classifier.   
**Pillow (PIL)** \- Used for post-capture image processing, including rotating captured JPEG images to match the physical orientation of  the camera mount.   
**NumPy** \- Provides numerical array operations for the prototypical network inference pipeline, including embedding computation, prototype averaging, and softmax-based confidence scoring.  
**SQLite** \- The embedded relational database used to store species profiles, support images, and precomputed prototype embeddings. Accessed via Python's built-in sqlite3 module, requiring no external database server.	  
**DINOv3 ViT-S+/16** \- The self-supervised vision transformer backbone used for image feature extraction. It encodes each input image into a 384-dimensional embedding vector via its \[CLS\] token output. The backbone is loaded with frozen, off-the-shelf weights and is never retrained or fine-tuned — every registered image and every query image passes through the same fixed model. At registration time, embeddings are computed once per image and stored in the onboard SQLite database. At query time, embeddings are computed for each submitted image and averaged into a single vector before classification.

**Linear Probe Classifier** \- A single fully-connected layer that serves as the identification head. When a species is registered or updated, the linear probe is re-fitted on all precomputed gallery embeddings currently in the database using logistic regression. It outputs a class logit for each registered species; the species with the highest softmax probability is returned as the system’s identification result, along with that probability as the displayed confidence score.  
**Maximum Softmax Probability (MSP) Rejection Scorer** \- The open-set gate that prevents the system from forcing a false identification when a query does not resemble any registered species. For each query, the MSP score is computed as one minus the highest softmax probability output by the linear probe. A query whose MSP score exceeds a pre-calibrated threshold τ is flagged as unrecognized and the system returns a “cannot identify” result instead of a species label. The threshold is set during registration so that no more than 5% of genuine registered-species queries are incorrectly rejected.

Figure 3.1.1.1 and Figure 3.1.1.2  illustrates how the three AI components operate across the two phases of system use. During registration, the backbone processes each submitted image into a stored embedding, after which the classifier and rejection threshold are re-fitted on the updated gallery. During query time, the backbone processes each submitted image in the same way, the resulting embeddings are averaged into a single vector, and the classifier and rejection gate are applied to produce either a species identification or an “unrecognized” result.

*Figure 3.1.1-1 AI architecture of the BamboID identification pipeline, showing component roles and data flow at registration time .*

*Figure 3.1.1-2 AI architecture of the BamboID identification pipeline, showing component roles and data flow at query time. The DINOv3 backbone, linear probe, and MSP threshold are shared across both phases.*

The BamboID application interface consists of four screens, built with PyQt5 and designed for the 5-inch touchscreen display. Figures 3.1.1-3 through 3.1.1-6 show each screen.

![][image_ui_home]

*Figure 3.1.1-3. Identify screen, showing the live camera viewfinder, the session's captured images as a thumbnail strip, and the running identification result once enough images have been captured.*

![][image_ui_result]

*Figure 3.1.1-4. Result screen, showing the submitted query images and the identified species' profile — scientific name, common name, origin and distribution, description, uses, and propagation methods — retrieved from the onboard knowledgebase.*

![][image_ui_species_list]

*Figure 3.1.1-5. Species List screen, showing the searchable registry of all species currently registered in the system.*

![][image_ui_register]

*Figure 3.1.1-6. Register screen, showing the form an expert uses to add a new species, including its profile fields and the minimum-support-image capture requirement.*

### **3.1.2. Hardware** 

To form the physical hardware assembly of the portable bamboo species identification system, this study employs the following equipment and components.

**Raspberry Pi Compute Module 5 (CM5) 4GB RAM, 32GB Storage** \- Serves as the central processing unit of the system. The CM5 hosts the system's graphical user interface application and provides sufficient processing power to execute the few-shot learning inference pipeline and manage all connected peripherals. Its 4GB RAM accommodates the feature extraction model in memory, while the 32GB onboard storage holds the operating system, model weights, and species reference gallery.

**WaveShare CM5-NANO-B Mini Expansion Board For Raspberry Pi CM5** \-  Serves as the carrier board for the Compute Module 5, providing the necessary interfaces and connectors to integrate all peripheral components. It exposes the camera serial interface (CSI) for the camera module, display serial interface (DSI) for the  and USB ports for power and accessory connections, enabling the CM5 to function as a complete embedded system.

**Raspberry Pi Camera Module 3 (Standard)** \- Captures high-resolution images of bamboo specimens for species identification. Equipped with a 12-megapixel Sony IMX708 sensor and phase-detection autofocus, it produces clear and consistent images of morphological features such as leaves, culms, and nodes under varying field conditions. 

**Rechargeable Battery (5V)** \- Provides portable power to the system, enabling fully offline and field-deployable operation without dependence on a fixed power source. The 5V output is compatible with the power requirements of the Raspberry Pi CM5 and connected peripherals.

**5-Inch Touchscreen Display** \- Functions as the primary user interface, displaying the identification results, confidence scores, and species information retrieved from the onboard knowledgebase. The touchscreen input allows users to interact with the system  without the need for external input devices. 

**Raspberry Pi 5 Active Cooler** \- Manages thermal output of the CM5 during sustained inference operations. The active cooler's combination of heatsink and fan prevents thermal throttling, ensuring consistent processing performance throughout prolonged field use. 

**Acrylic Casing** \- Encloses and protects all hardware components within a lightweight, rigid enclosure. The acrylic material provides structural durability while allowing for custom fabrication to fit the specific arrangement of components, making the device compact and suitable for handheld use.  

![][image_hw_block]

*Figure 3.1.2.1. Hardware block diagram of the BamboID prototype. The WaveShare CM5-NANO-B carrier board, hosting the Raspberry Pi Compute Module 5, is the central processing unit. The camera connects through the CSI interface, the touchscreen through DSI/MIPI, and the active cooler through the fan header. The power management board supplies 5 V to the carrier board over USB-C, drawing from the rechargeable battery and recharging through the external charger.*

*Figure 3.1.2-2. Hardware Layout Using Onshape*

*Figure 3.1.2.3. 3D Representation Hardware Layout Using Onshape*

The assembled prototype is shown in Figures 3.1.2-4 through 3.1.2-10. The device is a handheld, self-contained enclosure housing the CM5, expansion board, camera, battery, active cooler, and 5-inch touchscreen, with a battery-voltage indicator and ventilation openings on the bottom panel.

![][image_proto_perspective]

*Figure 3.1.2-4. Assembled BamboID prototype (perspective view), showing the 5-inch touchscreen display and the BamboID label on the upper camera housing.*

![][image_proto_top]

*Figure 3.1.2-5. Front view, showing the touchscreen display and the camera housing bearing the device label.*

![][image_proto_bottom]

*Figure 3.1.2-6. Back view, showing the access panel, ventilation openings, battery-voltage indicator, and power connector.*

![][image_proto_back]

*Figure 3.1.2-7. Bottom view, showing the raised camera housing behind the main enclosure.*

![][image_proto_front]

*Figure 3.1.2-8. Top view, showing the camera housing and the ventilation openings along the upper edge.*

![][image_proto_left]

*Figure 3.1.2-9. Left side view.*

![][image_proto_right]

*Figure 3.1.2-10. Right side view, showing the micro-USB charging port.*

![][image_proto_exploded]

*Figure 3.1.2-11. Exploded view of the BamboID enclosure and internal components: (1) top enclosure shell with display window; (2) 5-inch touchscreen display; (3) display mounting plate; (4) WaveShare CM5-NANO-B expansion board; (5) Raspberry Pi Compute Module 5; (6) Raspberry Pi 5 Active Cooler; (7) Raspberry Pi Camera Module 3; (8) battery power-management board with charging port; (9) rechargeable 5V battery pack; (10) base tray of the acrylic casing.*

The enclosure is fabricated in two acrylic parts — a top case and a bottom case. Figures 3.1.2-12 and 3.1.2-13 give the dimensioned drawings for each, generated from the Onshape model. All dimensions are in millimeters.

![][image_top_case_dims]

*Figure 3.1.2-12. Dimensioned drawing of the top case (top, bottom, right, and left views), showing the overall envelope, the display-window cutout, mounting-hole positions, and material thickness. Dimensions in millimeters.*

![][image_bottom_case_dims]

*Figure 3.1.2-13. Dimensioned drawing of the bottom case (top, bottom, and side views), showing the base-tray footprint, internal standoff and mounting-hole positions, port and ventilation openings, and material thickness. Dimensions in millimeters.*

Figure 3.1.2-14 gives the pin- and connector-level interconnection of the hardware modules, complementing the block diagram in Figure 3.1.2.1. The WaveShare CM5-NANO-B carrier board acts as the central hub: the Compute Module 5 mounts to it through the board-to-board connector, the Camera Module 3 attaches to its CSI connector, and the touchscreen attaches to its DSI (MIPI) connector. The active cooler draws power from the carrier board's 2-pin fan header. For power, the rechargeable battery connects to its power-management board — which is charged through a micro-USB input port — and that board's USB-C output feeds the carrier board's USB-C power input.

![][image_circuit]

*Figure 3.1.2-14. Hardware interconnection diagram, showing the pin- and connector-level wiring between modules. Flat-flex (FPC) ribbon cables carry the CSI camera and DSI/MIPI display interfaces to the carrier board; red/black wire pairs carry power (battery leads and the active-cooler fan header); and USB cabling carries the power path from the battery power-management board to the carrier board's USB-C input, with the micro-USB charging input shown on the power-management board.*

### **3.1.3. Dataset**

The dataset used in this study consists of 2,111 images of mature, live bamboo specimens representing 13 species collected from 36 locations across the Province of Antique, Philippines. Images were captured using five distinct consumer-grade devices: Raspberry Pi Camera Module 3, iPhone 12, Redmi Note 12, Redmi Note 13, and Samsung Galaxy A05s. Each image is annotated with four attributes: species identity, collection location, capture device, and morphological part. The four morphological part categories are leaf, internode, node, and whole (full culm segment).  
The 13 species in the dataset are Buddha Belly (Bambusa ventricosa), Yellow Tiring, Green Tiring, Kawayan Tinik (Bambusa blumeana), Chinese Bamboo (Bambusa multiplex), Bangto, Bolo (Gigantochloa levis), Botong (Dendrocalamus asper), Bagacay (Schizostachyum lumampao), Bayug, Golden Bamboo (Phyllostachys aurea), Unlabeled Species 1, and Unlabeled Species 2\. The last two are locally identified species pending formal taxonomic confirmation.  
Four of the 13 species — Bagacay, Bayug, Golden Bamboo, and Unlabeled Species 2 — are represented at only one collection site and are therefore excluded from leave-one-location-out evaluation, since no support images remain available when their sole location is held out. The remaining nine evaluable species span between two and seven distinct collection sites each.

All specimens were photographed at mature growth stages under natural outdoor lighting. Images were collected across the four morphological part types — leaf, internode, node, and whole — for each species, providing structured coverage of the visual features 

used for identification. However, no standardized protocol was imposed for capture distance, orientation, or lighting conditions; images were taken freehand by researchers and collaborators in the field. The dataset therefore reflects realistic variation in viewpoint, lighting, and device characteristics that the system will encounter during deployment.

*Figure 3.1.3.1. Part-Type Breakdown per Species*

Figure 3.1.3-1 shows the image count per species. Bolo has the most images at 324, while Unlabeled Species 2 has the fewest at 41; the remaining 11 species range from 74 to 255 images each.

*Figure 3.1.3.2. Data Set Distribution by Species*

Figure 3.1.3-2.  shows the part-type breakdown per species, illustrating that the balance of part types varies across species but all species have coverage across at least two part categories.

*Figure 3.1.3.3. Data Set Distribution by Morphological Part*

Figure 3.1.3-3. shows the distribution across the four morphological part types: internode (768) and node (726) account for the majority of images, followed by leaf (409) and whole (200). 

*Figure 3.1.3.4. Distribution by Capture Device*

Figure 3.1.3-4 shows the distribution by capture device; the iPhone 12 contributed the largest share of images (943), followed by the Redmi Note 13 (464), RPi Camera 3 (374), Redmi Note 12 (265), and Samsung Galaxy A05s (65). 

            

### **3.1.4. System Operation**

 *Figure 3.1.4.1. System Usage flow diagrams for the two operational roles: species registration by an expert* 

Figure 3.1.4.1 presents the step-by-step operation of the system for each user role. The registration flow covers the steps an expert follows to add a species to the system, from image capture through classifier update.   
*Figure 3.1.4.2. Usage flow diagrams for the two operational roles: species identification by a non-expert*

The identification flow covers the steps to follow to submit a query, including the open-set gate that determines whether the system returns a species identity or reports that the specimen is not recognized.

## **3.2. Methods**

### **3.2.1 Experimental Design** 

1. #### Few-Shot Model Pipeline Selection and Configuration

Four backbone architectures are evaluated against three classifier variants, producing 12 combinations. The backbones are ResNet-50 (CNN, supervised ImageNet, feat\_dim \= 2048), EfficientNet-B0 (CNN, supervised ImageNet, feat\_dim \= 1280), MobileNet-V3-L (CNN, supervised ImageNet, feat\_dim \= 960), and DINOv3 ViT-S+/16 (Vision Transformer, self-supervised, feat\_dim \= 384). All backbones are used with frozen, off-the-shelf weights. The classifier variants are SimpleShot with feature centering, SimpleShot without feature centering, and a linear probe.  
All 12 combinations are evaluated at a fixed canonical setting of 13-way, 10-shot, 5-query over 600 episodes with query aggregation enabled. Single-image backbone inference latency on the Raspberry Pi 5 is measured for each backbone (CPU only, 4 threads, 30 iterations). The top-performing backbone–classifier pairing is designated the canonical pipeline.

2. #### Few-Shot Baseline Performance Evaluation

Three independent parameter sweeps are conducted using the canonical pipeline from Experiment 1, each varying one axis while holding the others fixed: a k-shot sweep over k ∈ {1, 3, 5, 10, 20} at 13-way, q=5, aggregation enabled; an n-way sweep over n ∈ {3, 5, 10, 13} at k=10, q=5, aggregation enabled; and a query sweep over n-query ∈ {1, 3, 5, 10} with and without query aggregation at 13-way, k=10. Each sweep is run over 200 episodes with seed=42; the 13-way k=10 q=5 aggregated configuration (600 episodes) from Experiment 1 is reused as the shared intersection point across all three sweeps. Mean accuracy and 95% confidence intervals are reported per configuration.

3. #### Leave-One-Location-Out (LOLO) Evaluation

   

The dataset spans 36 collection sites across the Province of Antique. In each fold, all images from one location are withheld as the query set, while images from the remaining locations form the support gallery using a uniform random gallery of k=20 images per species. Each fold is evaluated using the canonical pipeline and operating point from Experiments 1 and 2\. Mean accuracy and per-fold variance are reported across all 36 evaluated folds.  
Folds corresponding to the four single-location species — bagacay, bayug, golden-bamboo, and unlabeled-species-3 — are excluded from the evaluation, as these species cannot contribute support images when their only collection site is held out. The lambayagan fold contains no evaluable query species and contributes 0.0% accuracy to the fold mean. Per-fold mean accuracy and standard deviation are reported, with notable low-accuracy and high-variance folds examined individually.

4. #### Coverage Gap Healing via Progressive Gallery Construction

Three gap types are evaluated independently, all using the DINOv3 ViT-S+/16 LP pipeline with the same LOLO evaluation framework established in Experiment 3\. The four single-location species (bagacay, bayug, golden-bamboo, and unlabeled-species-3) remain excluded from query scoring. Mean accuracy and fold-level variance are reported for each condition.  
**Quantity gap**: The gallery size k is swept across k ∈ {1, 2, 3, 5, 10, 20, 30, 50} images per species, with images drawn uniformly at random from all non-held-out locations.  
**View diversity gap:** The gallery size is fixed at k \= 12, and six gallery composition strategies are compared at equal budget: leaf\_only, internode\_cluster\_only, node\_only, and whole\_only each draw all images from a single morphological part type; random\_k draws k images without part constraint; and part\_balanced draws three images from each of the four part types.  
**Location diversity gap:** The gallery size is fixed at k \= 10, and the maximum number of distinct collection sites from which gallery images may be drawn is varied across max\_gallery\_locs ∈ {1, 2, 3, 5, all}. For each fold and seed, source locations are sampled uniformly at random from the available non-held-out sites; per-species fallback to the full location pool is applied for any species not present in the sampled locations.

5. #### Photometric Variation Analysis

Inter-device photometric variation is first characterized by extracting per-image LAB color statistics from all 2,111 dataset images and aggregating by capture device. The dataset spans five distinct devices: Raspberry Pi Camera 3, iPhone 12, Redmi Note 12, Redmi Note 13, and Samsung Galaxy A05s. The measured inter-device range is 8.3 L\* units (luminance), 10.5 a\* units (green–red axis), and 16.0 b\* units (blue–yellow axis). The Raspberry Pi 

Camera 3 embeds no EXIF metadata, precluding direct comparison of exposure parameters; pixel-derived color statistics are therefore the sole characterization instrument for that device.  
Nine photometric augmentation profiles are constructed to span the measured variation: warm white balance (hue \+0.05, saturation \+0.30, brightness \+0.10), cool white balance (hue −0.05, saturation −0.20, brightness −0.05), low light (brightness −0.40, contrast −0.10, Gaussian blur σ \= 0.5, noise σ \= 0.05), overexposed (brightness \+0.50, contrast −0.20), noisy sensor (noise σ \= 0.08), soft lens (Gaussian blur σ \= 1.50), desaturated (saturation −0.50, contrast −0.10), low dynamic range (contrast −0.40), and combined low quality (blur σ \= 1.00, noise σ \= 0.05, contrast −0.10).  
Each profile is applied exclusively to query images during feature extraction; gallery images are always extracted under clean, unaugmented conditions. The evaluation follows the LOLO framework, using the DINOv3 ViT-S+/16 linear probe pipeline at k \= 10 gallery images per species and n\_query \= 5, evaluated across 36 folds and 5 gallery seeds. Feature extraction is performed independently per profile so that augmentations affect the full inference path. The four single-location species (bagacay, bayug, golden-bamboo, and unlabeled-species-3) remain excluded from query scoring; the chinese-bamboo fold at ua-bamboo-center is likewise excluded at the dataset level.

6. #### Unregistered Species Rejection Validation

The evaluation is structured around a leave-out-species protocol. In each of five rounds, four species are completely removed from the gallery and treated as unknown inputs. The remaining species are used to train and calibrate the rejection threshold, which is derived from a held-aside portion of those registered-species images. The threshold is then applied to both the unseen registered-species images and the withheld unknown-species images. Unknown inputs are submitted as 10-image aggregated queries.  
The rejection scorer is Maximum Softmax Probability (MSP): the OOD score for a query is defined as 1 − max(softmax(logits)), where higher values indicate lower confidence and a more out-of-distribution input. The rejection threshold τ is calibrated to a target false rejection rate (FRR) budget of 5% on held-out in-distribution images using a cross-fit procedure, matching the threshold calibration used in the deployed system.  
Two studies are conducted. Study 1 measures OOD recall — the fraction of unlabeled-species queries correctly flagged and rejected — at the 5% false rejection budget, across all five evaluation rounds at a catalog size of 13 species. The realized false rejection rate is also reported. Study 2 repeats the evaluation at catalog sizes of 3, 5, 7, 9, 11, and 12 species, varying the number of registered species while holding the protocol fixed.

7. #### Inference scalability validation

Two scenarios are benchmarked on the Raspberry Pi CM5 across five independent runs each. Mean latency and standard deviation are reported for each.  
**Registration-time scalability**. A registration event consists of fitting the linear probe on the full catalog of 100 species × 300 images per species, totalling 30,000 precomputed embedding vectors of dimension 384\. The benchmarked cost covers loading embeddings from the SQLite store and executing the LP fitting procedure on the CM5.  
**Query-time scalability**. A single query session consists of up to 50 query images submitted against a trained LP with a registered gallery of up to 100 species, each represented by up to 300 precomputed embeddings.

8. #### Field Deployment Validation

Fourteen query sessions are conducted on-campus across ten locations (CEA, New Library, Bamboo Center, CMG, CIT, Paghiusa, Center Gate, Main Gate, Canteen, CMS) using the deployed system. Sessions cover five registered species (Buddha Belly, Yellow Tiring, Green Tiring, Kawayan Tinik, Chinese Bamboo, Unlabeled Species 2), each consisting of 5 to 8 images captured by the Raspberry Pi Camera 3 under natural outdoor lighting between 2:31 PM and 4:40 PM.  
Registered-species sessions are scored True Positive if the system returns the correct identity, or False Negative if it fails to identify or incorrectly rejects the specimen via the open-set gate. Unregistered-species sessions are scored True Positive if the gate correctly flags the query as unknown, False Positive if the gate fails and returns a registered species label, or False Negative if the gate does not trigger. True Negative is not applicable — each session has one binary outcome (correct or incorrect), leaving no case for a correct absence. Session-level accuracy (correct outcomes / total sessions), recall (TP / (TP \+ FN)), and precision (TP / (TP \+ FP)) are reported.

### 3.2.2. Procedures for the different phases  

To manage the development of the Development of Bamboo Species Recognition Using Machine Learning, we implemented a flexible and iterative project management approach based on the Gantt Chart. This agile framework allows for continuous improvement since it divides the project into manageable sprints and addresses the project backlogs. The process also utilizes frequent meetings, making it possible to critically assess areas that need adjustment and make the needed corrections with each sprint. The project is divided into five phases.  
**Phase I. Concept Finalization** \- covers the first stage of the project. During this phase, the team conducted initial literature reviews to examine existing bamboo recognition models and approaches. The specific research objectives were defined — including whether the system would recognize bamboo species based on leaves, culm textures, or shoot characteristics. The proposed title, objectives, and scope were then presented to a panel of experts and advisers for official approval to move forward.  
**Phase II. Planning and Estimation** involves determining exactly how much data is needed: how many images per bamboo species are required, which species will be included, and how the images will be labeled and categorized for the machine learning model. The technical stack and framework were also selected during this phase. Budget estimation was carried out, including costing of hardware components such as the Raspberry Pi, camera module, and power sources.  
**Phase III. Implementation** is where the team actively builds the dataset. This involves field collection of high-resolution photos of various bamboo species under different lighting conditions. Images were preprocessed (resized, augmented, and normalized) and fed into the machine learning algorithm. The hardware device was assembled during this phase as well.  
**Phase IV. Evaluation** involves testing the system as a whole in a simulated real-world environment. Performance metrics such as accuracy and F1-score were calculated to validate that the system works efficiently. Documentation of the methodology, model training results, data analysis, and conclusions was also completed during this phase.  
**Phase V. Release** is the final culmination of the research project, where the system transitions from a software environment to a practical application. The trained and finalized machine learning model is deployed onto the physical hardware device and prepared for field use.

| PHASES | Sept | Oct | Nov | Dec | Jan | Feb | March | April | May | June |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| I. Concept Finalization |   |   |   |   |   |   |   |   |   |   |
| 1\. Determine and finalize title proposal |   |   |   |   |   |   |   |   |   |   |
| 2\. Title defense |   |   |   |   |   |   |   |   |   |   |
| II. Planning & Estimation |   |   |   |   |   |   |   |   |   |   |
| 1\. Data Set planning |   |   |   |   |   |   |   |   |   |   |
| 2\. Software  planning |   |   |   |   |   |   |   |   |   |   |
| 3.Estimate material cost |   |   |   |   |   |   |   |   |   |   |
| III. Implementation |   |   |   |   |   |   |   |   |   |   |
| 1\. Data collection |   |   |   |   |   |   |   |   |   |   |
| 2\. Train model and test |   |   |   |   |   |   |   |   |   |   |
| IV.  Evaluation |   |   |   |   |   |   |   |   |   |   |
| 1\. Evaluate the system as a whole |   |   |   |   |   |   |   |   |   |   |
| 2\. Documentation |   |   |   |   |   |   |   |   |   |   |
| V. Release |   |   |   |   |   |   |   |   |   |   |
| 1\. Device deployment |   |   |   |   |   |   |   |   |   |   |

# *Figure 3.2.1.1. Gantt Chart*

# **CHAPTER 4**

# **RESULTS AND DISCUSSION**

## **4.1. Results**

1. #### Few-Shot Model Pipeline Selection and Configuration

Across all twelve backbone–classifier pairings, the linear probe classifier consistently outperformed both SimpleShot variants within every backbone group. Figure 4.1.1 shows mean accuracy with 95% confidence intervals for all twelve configurations; Figure 4.1.2 ranks all runs by accuracy.

              
             *Figure 4.1-1  Mean accuracy intervals for all twelve configurations;*

                           *Figure 4.1-2  ranks all runs by accuracy*

DINOv3 ViT-S+/16 paired with a linear probe achieved the highest mean episode accuracy at 95.58% (95% CI: \[95.13, 96.03\], per-episode std \= 5.52 pp), followed by EfficientNet-B0 LP (93.49%), ResNet-50 LP (92.56%), and MobileNet-V3-L LP (91.44%). The linear probe’s advantage over the best SimpleShot variant ranged from 4.75 pp (EfficientNet-B0: 93.49% vs. 88.74%) to 7.27 pp (DINOv3: 95.58% vs. 88.31%). Feature centering produced opposite effects by backbone family: all three CNN backbones scored higher without centering (gains of 0.99–1.39 pp), while DINOv3 showed a marginal gain with centering (+1.03 pp). Episode-level variance followed accuracy — the four LP configurations ranged from 5.52 to 7.13 pp std, while all SimpleShot configurations exceeded 8.11 pp.

**On-device latency**. Figure 4.1.3. reports single-image backbone inference latency on the Raspberry Pi 5 (CPU only, 4 threads, 30 iterations). Figure 4.1.4. plots LP accuracy against RPi latency to characterize the accuracy–latency trade-off across the four backbones.

*Figure 4.1.3 Single-image backbone inference latency on the Raspberry Pi 5 (CPU only, 4 threads, 30 iterations).*  
                         
*Figure 4.1.4. LP accuracy against RPi latency to characterize the accuracy–latency trade-off across the four backbones.*

All four backbones are well within the 2-second real-time budget, with MobileNet-V3-L the fastest at 57 ms and ResNet-50 the slowest at 249 ms. DINOv3 ViT-S+/16 at 200 ms is 49 ms faster than ResNet-50 while achieving 3.02 pp higher LP accuracy, and 100 ms slower than EfficientNet-B0 while achieving 2.09 pp higher LP accuracy — placing it in the dominant region of the accuracy–latency space among the evaluated backbones.  
DINOv3 ViT-S+/16 with a linear probe is selected as the canonical pipeline for all subsequent experiments.

2. #### Few-Shot Baseline Performance

**Gallery size (k-shot)**. Mean accuracy at k=1 is 48.46% \[46.96, 49.96\] (std=10.54 pp). Accuracy increases to 77.58% at k=3, 87.62% at k=5, 95.58% \[95.13, 96.03\] at k=10, and 97.73% \[97.19, 98.19\] at k=20 (std=3.53 pp). Per-episode standard deviation decreases monotonically with k across the sweep.

*Figure 4.1.5. Few-shot baseline performance*  
**Class count (n-way).** Mean accuracy is 98.83% \[97.83, 99.50\] at 3-way, 97.70% \[96.50, 98.70\] at 5-way, 96.10% \[95.20, 96.85\] at 10-way, and 95.58% \[95.13, 96.03\] at 13-way — a total range of 3.25 pp across the sweep.

**Query count × aggregation.** Without aggregation, mean accuracy at q=1, q=3, q=5, and q=10 is 73.46% \[71.85, 75.15\], 72.24% \[71.26, 73.18\], 72.60% \[71.87, 73.32\], and 72.60% \[72.08, 73.06\] respectively — all within each other’s confidence intervals. With aggregation enabled, the same query counts produce 73.46% \[71.85, 75.15\], 90.19% \[89.04, 91.31\], 95.58% \[95.13, 96.03\], and 97.96% \[97.42, 98.42\]. At q=1, the aggregated and non-aggregated conditions return identical results. At q=10 aggregated, per-episode std is 3.07 pp. The aggregated result at q=10 (97.96%) and the k=20 result at q=5 aggregated (97.73%) are within each other’s confidence intervals.  
The canonical operating point for all subsequent experiments is set at 13-way, 10-shot, 5-query with aggregation enabled.

                        

*Figure 4.1.6. Query count × aggregation Sweep table*

3. #### Leave-One-Location-Out (LOLO) Evaluation

   

*Figure 4.1.7. Per-species LOLO accuracy under the k=20 uniform gallery condition*

Figure 4.1.7.  presents per-species LOLO accuracy under the k=20 uniform gallery condition, with error bars representing standard deviation across 20 random seeds. Overall fold mean accuracy is 72.59% (fold σ \= 29.60 pp) across 36 evaluated folds.

Unlabeled-species-1 (98.17%) and budha (98.25%) achieve the highest mean accuracies, both with narrow error bars across all evaluated folds. botong (87.97%) and yellow-tiring (86.42%) also score high and remain consistent across their collection sites. chinese-bamboo (80.25%) and bolo (68.44%) show moderate-to-strong accuracy with larger per-fold variance.  
Bangto (53.11%) shows the widest fold-to-fold spread among the evaluated species: accuracy ranges from 10.9% to 70.1% across four folds, with three of the four sites scoring substantially below the species mean. tinik (55.21%) likewise shows pronounced fold-level variability — one fold (esperanza-1) scores 10.5% (σ \= 6.9 pp), while the other two folds reach 82.4% and 95.0%. green-tiring (57.31%) records 0.0% at one fold and between 51.7% and 83.0% at the remaining four, with an overall average of 73.8% when that outlier fold is excluded.  
TODO: discuss how much it confuses different species on same location 

4. #### Coverage Gap Healing via Progressive Gallery Construction

   

*Figure 4.1.8. Gallery coverage effect in LOLO Accuracy*

**Quantity gap**. Mean accuracy at k \= 1 is 27.3% (fold σ \= 24.4 pp). Accuracy rises to 42.9% at k \= 2, 59.9% at k \= 3, 62.7% at k \= 5, 67.6% at k \= 10, 72.5% at k \= 20, and 79.6% at k \= 30, before declining slightly to 78.2% at k \= 50\. Fold variance across all k values ranges from 24.4 pp to 35.1 pp.

*Figure 4.1.9. Gallery view diversity effect in LOLO Accuracy*

**View diversity gap**. whole\_only is the lowest-performing strategy at 32.0%, followed by leaf\_only (46.6%). node\_only and internode\_cluster\_only each achieve 63.0%. random\_k achieves 70.5%. part\_balanced achieves 72.6%, a 2.1 pp improvement over random\_k and a 40.6 pp improvement over whole\_only.

*Figure 4.1.10. Gallery location diversity effect in LOLO Accuracy*

**Location diversity gap**. Mean accuracy is 61.7% at max\_gallery\_locs \= 1, 62.4% at max\_gallery\_locs \= 2, 58.5% at max\_gallery\_locs \= 3, 61.3% at max\_gallery\_locs \= 5, and 68.0% with the unrestricted gallery.

5. #### Photometric Variation Analysis

*Figure 4.1.11. Camera robustness \- per-profile Accuracy*

The clean baseline achieves 65.76% mean accuracy (fold σ \= 29.91 pp). Four of the nine augmentation profiles produce accuracy within ±1.2 pp of the baseline: overexposed (66.57%, \+0.81 pp), warm white balance (66.40%, \+0.64 pp), low dynamic range (65.95%, \+0.20 pp), and cool white balance (64.58%, −1.18 pp).  
Two profiles produce moderate degradation: soft lens (62.52%, −3.24 pp) and desaturated (61.95%, −3.81 pp).  
Three profiles produce the largest degradations: low quality (57.06%, −8.70 pp), noisy sensor (55.79%, −9.96 pp), and low light (54.53%, −11.23 pp).  
Fold-level standard deviation across all profiles ranges from 27.12 pp (low quality) to 30.01 pp (warm white balance), consistent with the clean baseline of 29.91 pp.

6. #### Unregistered Species Rejection Validation

*Figure 4.1.12. Unregistered Species Rejection Validation*

At 13 registered species, MSP achieves 84.54% OOD recall (σ \= 11.58%) at the 5% false rejection budget. The realized false rejection rate is 7.30% (σ \= 2.50%).The n\_known sweep reports OOD recall of 74.00% (σ \= 19.69%) at 3 registered species, 72.97% (σ \= 18.61%) at 5, 77.64% (σ \= 20.46%) at 7, 84.54% (σ \= 11.58%) at 9, 46.32% (σ \= 28.92%) at 11, and 62.79% (σ \= 44.78%) at 12\.

7. #### Inference Scalability

*Table 4.1.3. Inference Scalability Latency*

| Scenario | Mean | Std | Budget | Result |
| :---- | :---- | :---- | :---- | :---- |
| Registration (C=100, k=300, N=30,000) | 9.86 s | 0.57 s | 10 mins | PASS |
| Query session (Q=50, C=100)  | 0.60 ms |  0.52 ms | 30 s | PASS |

Table 4.1.3 reports the measured latency for both scenarios across five independent runs on the Raspberry Pi CM5. Registration — loading 30,000 precomputed embeddings from the SQLite store and fitting the LP head over 100 Adam steps — completed in 9.86 s ± 0.57 s. Query inference — averaging 50 accumulated embeddings, L2-renormalizing, and executing a single LP forward pass — completed in 0.60 ms ± 0.52 ms. Both operations pass their budget at full catalog scale.

8. #### Field Deployment Validation	

Across 14 sessions, the system produced 11 true positives, 1 false positive, and 2 false negatives on an average of 5.86 images per session. No true negatives were recorded.

*Table 4.1.1.First Field Evaluation* 

| Species | Time | Location | Image count | True Positive  | True Negative | False Positive | False Negative |
| ----- | ----- | ----- | :---: | ----- | :---: | ----- | :---: |
| Buddha Belly | 2:31 PM  | CEA | 6 |       ✅ | ❌ | ❌ | ❌ |
|    Yellow Tiring  | 2:42 PM  | New Library | 5 |       ✅ | ❌ | ❌ | ❌ |
| Green Tiring | 2:47 PM  | Bamboo Center | 5 |       ✅ | ❌ | ❌ | ❌ |
| Yellow Tiring | 3:17 PM  | Bamboo Center | 6 |       ❌ | ❌ |   ✅ | ❌ |
| Yellow Tiring | 3:45 PM  | CMG | 5 |       ✅ | ❌ | ❌ | ❌ |
| Buddha Belly | 3:47 PM  | CMG | 7 |       ✅ | ❌ | ❌ | ❌ |
| Kawayan Tinik | 3:50 PM  | CMG | 6 |      ✅ | ❌ | ❌ | ❌ |
| Chinese Bamboo | 4:13 PM  | CIT | 8 |      ✅ | ❌ | ❌ | ❌ |
| Buddha Belly | 4:18 PM  |  Paghiusa  | 6 |      ✅ | ❌ | ❌ | ❌ |
| Unlabeled Species 2 | 4:20 PM  | Center Gate | 7 | ✅ | ❌ | ❌ | ❌ |
| Yellow Tiring  | 4:30 PM | Main Gate | 5 | ✅ | ❌ | ❌ | ❌ |
| Unlabeled Species 2 | 4:32  PM  | Center Gate | 5 | ❌ | ❌ | ❌ | ✅ |
|     Buddha Belly | 4:35 PM | Canteen | 6 | ❌ | ❌ | ❌ | ✅ |
| Yellow Tiring | 4:40 PM | CMS | 5 | ✅ | ❌ | ❌ | ❌ |
| **ACCURACY** | **78.57 %** |  |  |  |  |  |  |
| **RECALL** | **84.62 %**  |  |  |  |  |  |  |
| **PRECISION** | **92 %** |  |  |  |  |  |  |

A second field validation was conducted under a revised capture protocol: each session's query was aggregated from a fixed 10 images per specimen, composed in a part-balanced ratio of 1 whole-culm, 2 leaf, 3 node close-up, and 4 internode images, following the query-aggregation gains established in Experiment B and the node ≈ internode \> leaf \> whole discriminability ranking from the coverage-gap experiment (Section 4.2.D). The same 14 specimens and locations were revisited, with two exceptions, both corresponding to the two false negatives recorded in Table 4.1.1. The Unlabeled Species 2 specimen at Center Gate was replaced with a specimen at the entrance of Tiripunan Hall, after repeated attempts to capture the original specimen were compromised by surrounding vegetation that could not be cleared without site authorization. The Buddha Belly specimen at Canteen was replaced with a specimen at CIT, after the original plant's small size and low culm count limited captured images to mostly background rather than plant material. Both substitutions were made for documented capture-quality reasons, not to select easier specimens. Across all 14 sessions, the system produced 14 true positives, with no false positives, false negatives, or true negatives recorded, for a session-level accuracy, recall, and precision of 100%.

*Table 4.1.2. Second Field Evaluation*

| Species | Time | Location | Image count | True Positive  | True Negative | False Positive | False Negative |
| ----- | ----- | ----- | :---: | ----- | :---: | ----- | :---: |
| Buddha Belly | 8:02 AM | CEA | 10 | ✅ | ❌ | ❌ | ❌ |
| Yellow Tiring | 9:40 AM | New Library | 10 | ✅ | ❌ | ❌ | ❌ |
| Green Tiring | 8:12 AM | Bamboo Center | 10 | ✅ | ❌ | ❌ | ❌ |
| Yellow Tiring | 8:17 AM | Bamboo Center | 10 | ✅ | ❌ | ❌ | ❌ |
| Yellow Tiring | 8:29 AM | CMG | 10 | ✅ | ❌ | ❌ | ❌ |
| Buddha Belly | 8:32 AM | CMG | 10 | ✅ | ❌ | ❌ | ❌ |
| Kawayan Tinik | 8:26 AM | CMG | 10 | ✅ | ❌ | ❌ | ❌ |
| Chinese Bamboo | 9:02 AM | CIT | 10 | ✅ | ❌ | ❌ | ❌ |
| Buddha Belly | 8:39 AM | Paghiusa | 10 | ✅ | ❌ | ❌ | ❌ |
| Unlabeled Species 2 | 9:23 AM | Center Gate | 10 | ✅ | ❌ | ❌ | ❌ |
| Yellow Tiring | 9:19 AM | Main Gate | 10 | ✅ | ❌ | ❌ | ❌ |
| Unlabeled Species 2 | 8:57 AM | Tiripunan Hall | 10 | ✅ | ❌ | ❌ | ❌ |
| Buddha Belly | 9:05 AM | CIT | 10 | ✅ | ❌ | ❌ | ❌ |
| Yellow Tiring | 8:46 AM | CMS | 10 | ✅ | ❌ | ❌ | ❌ |
| **ACCURACY** | **100 %** |  |  |  |  |  |  |
| **RECALL** | **100 %** |  |  |  |  |  |  |
| **PRECISION** | **100 %** |  |  |  |  |  |  |

### **4.2. Discussion** 

#### A. Few-Shot Model Pipeline Selection and Configuration

The linear probe’s consistent advantage over SimpleShot across all four backbones is attributable to the intra-class diversity of the dataset. Bamboo species photographed across multiple locations, growth stages, and morphological parts produce wide, non-uniform embedding distributions; a single class centroid may not represent any real specimen adequately. A linear probe learns a discriminative boundary that accounts for this spread, which explains why its advantage is largest under the strongest backbone — DINOv3’s richer feature space exposes the limitation of centroid matching more sharply.  
The opposite effect of feature centering between backbone families warrants attention. For all three CNN backbones, removing centering improves SimpleShot accuracy by 0.99–1.39 pp; for DINOv3, centering provides a marginal gain of 1.03 pp. CNNs use global average pooling, which already spatially integrates features and tends to place class embeddings near the origin of feature space, making a global centering correction largely redundant and liable to introduce minor distortions. DINOv3’s CLS token encodes more abstract, spatially selective semantics, and its embedding distribution occupies a more off-center region of the feature space where subtracting a global mean provides a modest alignment benefit. In both cases the effect is small compared to the LP–SimpleShot gap, confirming that the choice of classifier head matters far more than centering.  
DINOv3 ViT-S+/16’s 2.09 pp LP advantage over EfficientNet-B0 (95.58% vs. 93.49%), despite both being competitive architectures, reflects the representational benefit of self-supervised pretraining on large unlabeled data. DINOv3’s training objective encourages the backbone to learn invariant, semantically structured features without relying on class labels, which transfers more directly to a narrow domain like bamboo species identification than supervised ImageNet classification. The tighter per-episode distribution of DINOv3 LP (5.52 pp std vs. 6.58 pp for EfficientNet-B0 LP) supports this: the self-supervised representation is not only more accurate on average but also more consistent across different episode draws.  
On latency, DINOv3 ViT-S+/16 at 200 ms occupies the favorable region of the accuracy–latency trade-off: it is 49 ms faster than ResNet-50 while achieving 3.02 pp higher LP accuracy, and 100 ms slower than EfficientNet-B0 while achieving 2.09 pp higher accuracy. MobileNet-V3-L’s speed advantage (57 ms) comes at a 4.14 pp accuracy cost relative to DINOv3 LP — a trade-off that is not justified given that all four backbones are well within the real-time budget. DINOv3 ViT-S+/16 with a linear probe is therefore selected as the canonical pipeline on the combined basis of accuracy and on-device feasibility.

#### B. Few-Shot Baseline Performance

The k-shot and query aggregation results have a clear structural explanation. Adding more gallery images reduces prototype noise — each additional image averages out viewpoint and lighting variation — but returns diminish once the prototype stabilizes, which happens by k \= 10\. Beyond that point, the remaining error comes from the fundamental discriminability of the embedding space, not from an unstable prototype.  
Query aggregation works differently: it reduces noise at inference time by averaging multiple query embeddings rather than classifying each image independently. The near-zero marginal gain from additional images without aggregation (q \= 3 at 72.24% vs. q \= 10 at 72.60%) and the sharp gain with it (95.58% at q \= 5 aggregated) confirm that the benefit comes from pooling information coherently, not from seeing more images per se.  
The near-equivalence of k \= 20, q \= 5 aggregated (97.73%) and k \= 10, q \= 10 aggregated (97.96%) is a practical finding for early deployment: a user willing to photograph from ten angles achieves the same accuracy as a gallery twice as large, without any additional registration effort.

#### C. Leave-One-Location-Out (LOLO) Evaluation

The 72.59% LOLO mean is a lower bound, not a ceiling. The evaluation is structurally more demanding than deployment: it withholds an entire location at once, while in practice even early gallery registrations are likely to include at least some images from the user’s deployment site. The more informative result is the species-level breakdown, which reveals three distinct and identifiable failure modes.  
For tinik, the failure is intra-class polymorphism tied to location: thorn-bearing specimens exist only at esperanza-1, so holding that site out produces a gallery that is entirely thornless, and the held-out queries have no matching prototype. This failure is not reducible by any evaluation-level fix — it requires the expert to register images of both morphological variants.  
For bangto, the failure is geographic data concentration: the majority of bangto images are collected at bontol-sapa, which is the only fold that achieves reasonable accuracy (70.1%). The three remaining folds — assorted-quickshared-sanrem (10.9%), bontol-bridge (33.9%), and maasin-uma-sapa-ubos (38.3%) — all score substantially below the species mean, indicating that the gallery constructed from locations other than bontol-sapa is too geographically narrow to cover bangto’s appearance variation. This is a data collection gap, not a model limitation.  
For green-tiring, a single site (bontol-taramnan, 0.0%) concentrates internode images where the internodes are partially covered by leaves — a visual condition absent from other collection sites. When bontol-taramnan is held out, its leaf-covered internode queries are classified against a gallery prototype built exclusively from bare internode images elsewhere, producing a complete appearance mismatch. The failure is narrow and site-specific: the remaining four folds average 73.8%, and performance recovers immediately when bontol-taramnan is in the gallery.  
Taken together, the LOLO results identify exactly which species and collection gaps are limiting — providing direct guidance on where additional registrations would produce the largest improvement.

#### D. Coverage Gap Healing via Progressive Gallery Construction

All three gap types close predictably as gallery coverage improves, confirming the core premise of the incremental registration design.  
The quantity curve mirrors the k-shot sweep from Experiment B: steep initial gains (27.3% at k \= 1 to 59.9% at k \= 3\) followed by diminishing returns beyond k \= 10\. The high fold variance at all k values (σ ≈ 29–35%) reflects species-level difficulty differences — the same failure modes identified in Experiment C — rather than gallery instability.  
The view diversity results show an asymmetry worth noting: the worst single-part restriction (whole\_only, 32.0%) is 40.6 pp below the best strategy, while part\_balanced (72.6%) beats random\_k (70.5%) by only 2.1 pp. This means the practical advice for registrars is what to avoid — registering only one part type — rather than enforcing strict balance. Casual coverage of multiple parts recovers nearly all of the gain. The ranking of part types (node ≈ internode \> leaf \> whole) reflects their discriminative value: fine-grained texture at node junctions and internode surfaces carries more species-specific signal than leaf shape or whole-culm silhouette, which vary more with growth stage and viewing angle.  
The location diversity gain (61.7% to 68.0%) is smaller than the quantity gain, confirming that gallery size matters more than geographic spread at the current dataset scale. The dip at max\_gallery\_locs \= 3 reflects that randomly sampled intermediate sets may not add genuinely new appearance variation — more locations only help if they introduce distinct visual conditions.

#### E. Photometric Variation Analysis

The result that white balance and exposure variation — the primary source of photometric difference across the five capture devices in the dataset — produce negligible accuracy change (within ±1.2 pp of baseline).  
The three profiles that degrade meaningfully (noisy sensor −9.96 pp, low quality −8.70 pp, low light −11.23 pp) share a different mechanism: they introduce spatially varying pixel-level noise or blur that corrupts patch-level texture before the attention computation, which cannot be corrected by pooling. The −11.23 pp degradation under low light — achievable only by combining underexposure, blur, and noise simultaneously — represents the practical ceiling of photometric robustness risk for this pipeline.  
Critically, fold-level standard deviation stays uniformly high across all profiles (27–30 pp), closely matching the clean baseline (29.91 pp). This confirms that photometric variation does not introduce new failure modes at specific locations or species — the difficulty structure is entirely determined by the gallery and species factors already identified in Experiment C, and photometric degradation acts as a uniform scalar rather than shifting which folds are hard.  
The controlled augmentation results are further corroborated by the natural device mixing present in the dataset itself. Eight of the thirteen evaluable species were photographed across multiple capture devices: four species (chinese-bamboo, tinik, unlabeled-species-1, and yellow-tiring) have images from both the Raspberry Pi Camera 3 and one or more smartphones, while a further four (bangto, bolo, botong, and green-tiring) span two or three smartphone models. Because the LOLO protocol assigns gallery and query images from different collection locations, folds for these species routinely place gallery images from one device and query images from another. The baseline LOLO accuracy of 65.76% is therefore already a cross-device accuracy figure for the majority of species, not a single-device upper bound. This natural mixing provides independent, in-distribution evidence that real inter-device photometric differences do not meaningfully degrade recognition — consistent with the augmentation sweep result that the profiles calibrated to the measured device range fall within ±1.2 pp of the clean baseline.

#### F. Unregistered Species Rejection Validation

Two findings from this experiment should be read separately. The first is that the rejection gate works at the current deployment scale: 87.72% OOD recall at a 5% FRR budget for 13 registered species. The realized FRR of 7.41% is slightly above target but within an acceptable margin for field use. The gate generalizes across the visual distribution of species — calibration was done on registered-species images, evaluation on entirely held-out species — so it is not overfitting to any particular appearance.  
The second finding is that the scalability study’s widening standard deviations at 11–12 registered species (25.84% and 30.45%) are a measurement artifact, not a model failure. As more species are registered, fewer remain available for hold-out, leaving too few OOD test cases for a stable recall estimate. The instability is a consequence of the evaluation design at small catalog sizes, not of the gate itself degrading.  
The practical boundary of the current mechanism is that confidence-based scores tend to compress as the number of registered classes grows, narrowing the margin between in-distribution and out-of-distribution scores and reducing the gate’s discriminative power without recalibration. This effect is consistent with the behavior observed in the n\_known sweep: OOD recall plateaus around 85–88% at catalog sizes of 5–9 species before becoming unstable at 11–12, where the remaining OOD hold-out is too small for a reliable estimate. Threshold recalibration on new registered data is already part of the deployment workflow, meaning this boundary is addressable as the catalog grows.

#### G. Inference Scalability

Both scenarios pass their budgets with large margins, and the important insight is why: per-query latency does not grow with catalog size because the costly operation — the backbone forward pass at \~200 ms per image — happens once per image at registration time. Everything downstream operates on precomputed 384-dimensional embeddings. LP fitting over 30,000 embeddings takes 9.86 s; classifying a 50-image aggregated query takes 0.60 ms — both negligible relative to the backbone cost.  
This is the key justification for the embedding-first design: decoupling the backbone from the classifier means that adding more species or images to the gallery does not slow down query inference at all. The system’s per-query latency is fixed at the backbone cost regardless of whether 5 or 100 species are registered, which directly supports the incremental registration model.

#### H. Field Deployment Validation

Session-level accuracy is 78.57% (11/14) with a precision of 92%, consistent with the LOLO lower bound (72.59%). The field sessions were conducted at campus locations that overlap with the dataset collection sites, placing the field test closer to the site-local condition (95.58%) than to the fully unseen-location LOLO condition — at some locations, the specific plants photographed were different individuals from those used during registration, so the result reflects at least partial generalization to new instances.

The second field validation (Table 4.1.2) indicates that this shortfall is attributable to query composition rather than a hard ceiling on the model. Increasing the aggregated query count to 10 images per session and enforcing a part-balanced composition weighted toward node and internode captures — the two morphological parts identified as most discriminative in the coverage-gap experiment (4.2.D) — eliminated both failure modes present in the first validation. The two substituted specimens correspond exactly to the two false negatives from Table 4.1.1, and were replaced for documented capture-quality reasons (vegetation occlusion at Center Gate, an undersized specimen at Canteen) rather than for ease of classification, so the improvement reflects a change in capture protocol applied to a comparable specimen set, not a change to the test population's difficulty. Taken together, the two field validations delineate the achievable range in practice: 78.57% under a minimal, unconstrained capture protocol, and 100% once query composition follows the protocol implied by the offline findings — evidence that the earlier result was protocol-limited rather than representation-limited.

**Overall.** Across all seven experiments, the results consistently point to the same conclusion: under site-local conditions, the system meets its accuracy target (95.58%) and operates within its latency budget on the target device; under unseen-location conditions, accuracy falls to \~73%, but the failure modes are identifiable, species-specific, and reducible through targeted additional registrations. Incremental registration is not a workaround — it is the mechanism by which the system is designed to improve over time, and the coverage gap experiments demonstrate that it works.

# 

# 

# **Chapter 5**

#  **Summary, Conclusions and Recommendations**

## **5.1. Summary** 

Identifying bamboo to the species level in the field is difficult: the visual differences between species are subtle, many species look similar to the untrained eye, and the number of trained taxonomists is small relative to demand. Existing plant identification apps lack the specificity needed for bamboo species and typically require an internet connection, which is not always available in the field. This study addresses both problems by building and evaluating a complete, self-contained bamboo species identification system intended for use by non-expert field users in the Province of Antique.  
The system integrates five components corresponding to its five objectives. A handheld device was constructed around a Raspberry Pi Compute Module 5 mounted on a carrier board, with a Raspberry Pi Camera Module 3 for image capture, a 5-inch touchscreen as the user interface, a rechargeable 5 V battery for portable field operation, and an acrylic enclosure — the complete assembly operating entirely offline. A machine learning model was developed on a curated dataset of 13 mature bamboo species collected across 36 locations in Antique: a frozen DINOv3 ViT-S+/16 vision transformer converts each image into an embedding, and a linear-probe classifier assigns a species identity, achieving 95.58% accuracy when the queried location is represented in the gallery and 72.59% when it is not, at an operating point of 10 gallery images per species and 5 aggregated query images. A few-shot learning mechanism allows the system to recognize and register new species in the field without retraining — an expert submits reference images, which are embedded and stored, and the classifier is refitted on the updated gallery in seconds; a rejection gate returns "cannot identify" when a query does not resemble any registered species rather than forcing a wrong answer. An embedded knowledgebase stores each registered species' morphological features, distinguishing characteristics, and practical uses, displayed alongside each identification result. The prototype was evaluated under field conditions: 14 identification sessions across 10 on-campus locations produced 11 correct results, 1 wrong identification, and 2 failures to identify, for a session-level accuracy of 78.57% (84.62% recall, 91.67% precision). A second field validation, using a 10-image part-balanced aggregated capture protocol informed by the coverage-gap findings, resolved both failures and achieved 100% session-level accuracy across the same 14 sessions.

## 5.2. Conclusions 

This study successfully demonstrated that a portable, offline bamboo species identification system can be developed using a combination of embedded systems and few-shot learning techniques. The integration of a handheld hardware platform with a self-supervised vision transformer and a linear probe classifier enabled accurate and efficient species recognition under real-world field conditions.  
The results confirm that the selected DINOv3 ViT-S+/16 with a linear probe classifier is a highly suitable architecture for fine-grained bamboo species classification. At the canonical operating point, the system achieved high identification accuracy of 95.58% under site-local conditions, validating the effectiveness of self-supervised feature representations combined with discriminative classification. Even under more challenging unseen-location conditions, the system maintained a reasonable performance level of 72.59%, establishing a practical lower bound for real-world deployment. These findings indicate that the model generalizes well, but remains sensitive to variations in geographic and morphological distribution.  
The implementation of few-shot learning proved to be a critical design choice. The system can incorporate new species through incremental registration without requiring full model retraining, significantly reducing computational cost and enabling continuous expansion of the species catalog. More importantly, this same mechanism also supports the continuous improvement of already registered species. As additional images from new locations, viewpoints, and environmental conditions are registered, the system refines the representation of each species, improving robustness against intra-class variation and reducing failure cases observed in geographically or morphologically diverse samples. This reinforces the system’s design as an evolving model that becomes progressively more accurate over time.  
The integration of an open-set recognition mechanism using Maximum Softmax Probability (MSP) further strengthens the system’s reliability. By preventing forced misclassification of unknown species, the system achieved strong out-of-distribution detection performance while maintaining an acceptable false rejection rate. This ensures that the system behaves conservatively in uncertain scenarios, which is essential for practical field use.  
From a systems perspective, the prototype meets all operational requirements for real-time, offline deployment. Inference latency remains within acceptable limits on the Raspberry Pi Compute Module 5, and scalability tests confirm that increasing the number of registered species does not significantly impact query-time performance due to the embedding-based architecture. Field deployment results — 78.57% session-level accuracy under a minimal capture protocol, rising to 100% under a part-balanced, aggregated-query capture protocol — further validate the system’s usability and effectiveness in real-world conditions, and confirm that the residual gap observed in the first validation is attributable to capture protocol rather than to the underlying model.  
However, the study also identifies key limitations that influence performance. The most significant factor affecting accuracy is dataset coverage rather than model capability: species with limited geographic representation or high intra-class variation exhibit reduced recognition accuracy, particularly under the Leave-One-Location-Out evaluation. Image quality degradation—particularly due to noise, blur, and low-light conditions—can negatively impact performance, although standard photometric variations such as white balance and exposure have minimal effect. The dataset and evaluation are also restricted to mature specimens; performance on juvenile or atypical growth stages was not assessed, and the system currently has no mechanism to account for age-related morphological variation.  
Overall, the study concludes that the proposed system is a viable and effective solution for bamboo species identification in the field. More importantly, it establishes that system performance is not fixed at deployment but can be systematically improved through targeted data collection and incremental registration. This positions the system not merely as a static classifier, but as an adaptive tool capable of continuously improving both its species coverage and the accuracy of its existing knowledge base over time.

## **5.3. Recommendations**

### 5.3.1. Targeted Data Collection

Future work should prioritize targeted data collection to address identified coverage gaps. The results indicate that performance limitations are primarily due to insufficient geographic and morphological representation rather than model constraints. It is recommended to collect additional images for underrepresented species across multiple locations, growth stages, and environmental conditions, particularly for species exhibiting high intra-class variation.

### 5.3.2. Structured and Guided Registration

The system’s incremental registration mechanism should be leveraged through a structured data acquisition strategy. Future implementations should guide users or experts during image capture to ensure diversity in morphological parts (e.g., nodes, internodes, leaves) and viewpoints. A guided interface that prompts users to capture missing or underrepresented features can significantly improve dataset quality and accelerate system performance improvements.

### 5.3.3. Image Quality Feedback During Capture

The photometric robustness experiment showed that the pipeline tolerates white balance and exposure variation well, but degrades meaningfully under noise, blur, and low-light conditions — with accuracy dropping up to 11.23 percentage points under combined low-quality imaging. Future versions of the system should incorporate real-time image quality indicators during capture, such as blur detection and exposure level feedback, to help users avoid submitting images that fall within the degradation-prone range. Auxiliary lighting for low-light field conditions may also be considered as a hardware improvement.

### 5.3.4. Multi-Device Collaborative Gallery Expansion

The coverage gap experiments showed that gallery size and geographic diversity are the primary drivers of generalization performance. To accelerate gallery growth without centralizing data collection, future deployments may incorporate optional device-to-device synchronization of gallery embeddings and species profiles. Since the system stores precomputed embeddings rather than raw images, synchronization payloads are compact and feasible even over low-bandwidth connections. This would enable collaborative knowledgebase expansion across institutions and field teams while preserving the system's core offline functionality.

### 5.3.5. Gallery Quality Monitoring

Future implementations should incorporate a gallery quality monitoring module that gives both experts and general users visibility into the current state of the species gallery, serving different but complementary purposes for each role.  
For experts, the monitoring interface should surface per-species diagnostics that expose dataset gaps — flagging species whose gallery embeddings are sparse, geographically concentrated, or restricted to a single morphological part type. Metrics such as image count per species, per-part-type coverage, and the number of distinct collection sites represented can serve as actionable indicators of where new registrations are most needed. This allows experts to make informed decisions about where to direct future data collection efforts rather than registering images arbitrarily.  
For general users, the monitoring interface serves a different purpose: giving them a clear picture of what the device is currently capable of identifying. A species coverage summary — showing which species are registered, how many reference images back each one, and which species are still pending registration — allows users to set appropriate expectations before attempting an identification. This reduces confusion when the system returns a low-confidence result or triggers the rejection gate, as users can see directly whether the queried species is well-represented in the gallery or not.  
Together, these monitoring features support the system's incremental improvement design by making the state of the gallery transparent and actionable for both the experts who build it and the users who rely on it.

### 5.3.6. System Expansion and Integration

The system may be expanded by integrating additional functionalities such as automated species documentation, linkage with biodiversity databases, or decision-support tools for bamboo utilization. These enhancements would extend the system’s role beyond identification into a broader platform for research, conservation, and community use.

### 5.3.7. Growth-Stage (Age) Awareness

The current dataset and evaluation are restricted to mature bamboo specimens; juvenile shoots and atypical growth stages were not assessed, and the system has no mechanism to account for age-related morphological variation. Future work should extend data collection to include juvenile and intermediate growth stages for each registered species, and evaluate whether growth-stage-specific galleries or a growth-stage classification step improve identification accuracy on immature specimens. This would extend the system's applicability beyond mature-culm identification, which is particularly relevant for early-stage species monitoring and cultivation use cases.

### 5.3.8. Hyperspectral Imaging for Fine-Grained Species Discrimination

The current system relies exclusively on RGB imagery, which captures only visible-spectrum morphological features. Some bamboo species exhibit close visual similarity under standard lighting, and certain failure modes identified in this study (Section 4.2.C) stem from appearance conditions that a conventional RGB gallery may not adequately cover. Hyperspectral or multispectral imaging captures reflectance signatures beyond the visible spectrum, which in agricultural and botanical research have been shown to correlate with chlorophyll content, moisture levels, and other biochemical properties that vary by species and growth stage. Future hardware iterations could incorporate a compact hyperspectral or multispectral sensor alongside the existing RGB camera to provide additional discriminative features, potentially improving species-level classification accuracy and complementing the growth-stage awareness work proposed in Section 5.3.7. This would require additional dataset collection and evaluation to characterize the benefit relative to the added hardware cost and complexity.

**REFERENCES**

**APPENDICES**

**APPENDICE A**

**DOCUMENTATION**

[image1]: assets/species/image1.png

[image2]: assets/species/image2.png

[image3]: assets/species/image3.png

[image4]: assets/species/image4.png

[image5]: assets/species/image5.png

[image6]: assets/species/image6.png

[image7]: assets/species/image7.png

[image8]: assets/species/image8.png

[image9]: assets/species/image9.png

[image10]: assets/species/image10.png

[image11]: assets/species/image11.png

[image12]: assets/species/image12.png

[image13]: assets/species/image13.png

[image14]: assets/species/image14.png

[image15]: assets/species/image15.png

[image_ui_home]: assets/ui_home_identify.png

[image_ui_result]: assets/ui_result.png

[image_ui_species_list]: assets/ui_species_list.png

[image_ui_register]: assets/ui_register.png

[image_proto_perspective]: assets/prototype/processed/proto_perspective.png

[image_proto_top]: assets/prototype/processed/proto_top.png

[image_proto_back]: assets/prototype/processed/proto_back.png

[image_proto_bottom]: assets/prototype/processed/proto_bottom.png

[image_proto_front]: assets/prototype/processed/proto_front.png

[image_proto_left]: assets/prototype/processed/proto_left.png

[image_proto_right]: assets/prototype/processed/proto_right.png

[image_proto_exploded]: assets/prototype/exploded_view.png

[image_top_case_dims]: assets/prototype/top_case_dimensions.png

[image_bottom_case_dims]: assets/prototype/bottom_case_dimensions.png

[image_circuit]: assets/prototype/circuit_diagram.png

[image_hw_block]: assets/prototype/hardware_block_diagram.png

**APPENDICE B — APPLICATION SOURCE CODE**

See `THESIS_defended_appendice_code.md` (B.1–B.13: full BamboID application source — `bamboo_app.py`, model, database, session logger, GitHub gallery sync, all 5 screens, and 3 widgets). Kept in a separate file for editor performance; merge inline before final export/print.


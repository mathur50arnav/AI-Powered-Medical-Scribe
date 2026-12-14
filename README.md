# AI-Powered-Medical-Scribe
This project was made to listen and transcribe the conversations between a doctor and their patient giving in the end a prescription on the basis of the doctors suggested medication, while maintaining the confidentiality of the patient by temporarily saving the paitent's voice for transcription and for context for the AI model.

Today, doctors are overburdened by clinical paperwork. For every hour the doctor spends 
helping and examining a patient, they have to spend two hours typing notes into a computer to 
digitally store the patient’s data. Due to this the doctors feel burnt out and tired, which leads to 
serious medical mistakes like improper examination of the patients. It also at some level hurts 
the relationship between the doctors and the patients because the doctor has to stare at the 
computer screen instead of listening to the patient and the patient due to this does not feel very 
comfortable and open in front of the doctor. Current recording tools does not help much because 
they often get confused by the background noises in the hospital / clinic and thus create messy 
transcriptions of the conversation between the doctor and the patient. 

Our project uses AI technology to solve this problem. We have created a voice fingerprint 
system that recognizes only the doctor’s voice and ignores all other voices and noises in the 
room. The system listens to the conversation while focusing only on the doctor’s voice and thus 
capturing only what the doctor is saying and automatically transcribes and provides with a fully 
ready professional medical prescription for the doctor to review it and then approve it in case 
any changes are needed. This hands-free fully automated system handles the boring computer 
work so the doctors can focus more on examining the patients and correctly diagnose the 
patient. 

The project follows a simple four step plan to make sure that the final prescriptions are accurate 
and private. Firstly, the system listens for voices and ignores silence and any other noise that 
might be there in the background. Second, it uses voice fingerprint to make sure it only listens 
to the doctor and ignores everyone else by comparing the voice fingerprint and the voice it is 
listening to in real time. Third, it turns the doctor's speech into text using an open-source AI 
Transcription Model. Fourth, another AI model is used to carefully analyze the text to find 
important medical facts, medicine names and instructions given by the doctor and ignore all the 
other things that might be in the transcription (Like daily general greetings, etc.). This entire 
project is built to run on a standard computer / laptop using Python and specific open-source 
AI models so that the doctors do not need to rely on the availability of high-end computers / 
laptops to use this to make their lives easier.

The results show that the AI scribe works fast and accurately without needing an expensive 
high-end computer / laptop. It can take a messy transcription and instantly turn it into a clean, 
professional medical prescription. It also keeps data of the patient safe by running locally on 
the doctor’s computer rather than sending private information over the internet to AI models 
via API calls. But as most open-source AI Transcription models are trained on US accents the 
model does struggles to understand the diverse Indian accents and languages. As most of the 
transcription models are trained for normal conversational English and not trained to detect 

medical terminologies and medicine names, the model does struggles to understand and 
correctly transcribe difficult to pronounce terminologies and medicine names. 
In conclusion, this technology can helps fix the problem of doctor burnout by taking away the 
stress of paperwork. But the model needs to be trained more on some specific parts to increase 
accuracy to understand the terminologies and also to make it understand the diverse accents and 
languages spoken across India.

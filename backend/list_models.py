# Save as: list_models.py in backend folder
# Run: python list_models.py

import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("❌ GEMINI_API_KEY not found!")
    exit(1)

print("="*70)
print("📋 AVAILABLE GEMINI MODELS FOR YOUR API KEY")
print("="*70)

genai.configure(api_key=api_key)

print(f"\n✅ API Key: {api_key[:20]}...\n")

try:
    models = list(genai.list_models())
    
    print(f"Found {len(models)} total models\n")
    
    # Filter models that support generateContent
    generation_models = []
    
    for model in models:
        supports_generation = 'generateContent' in model.supported_generation_methods
        
        if supports_generation:
            generation_models.append(model)
            print(f"✅ {model.name}")
            print(f"   Display Name: {model.display_name}")
            print(f"   Description: {model.description[:80]}...")
            print(f"   Supported: {', '.join(model.supported_generation_methods)}")
            print()
    
    if not generation_models:
        print("❌ No models support text generation (generateContent)")
        print("\n💡 This might mean:")
        print("   1. Your API key is newly created (wait 5-10 minutes)")
        print("   2. Your API key has restrictions")
        print("   3. You need to enable Gemini API in Google Cloud Console")
    else:
        print("="*70)
        print(f"✅ YOU HAVE {len(generation_models)} MODELS AVAILABLE FOR TEXT GENERATION")
        print("="*70)
        print("\n🎯 RECOMMENDED MODEL TO USE:")
        print(f"   {generation_models[0].name}")
        print("\n💡 Add this to your chain.py:")
        print(f"   _gemini_model = genai.GenerativeModel('{generation_models[0].name}')")
        print("="*70)

except Exception as e:
    print(f"❌ Error: {e}")
    print("\n💡 Troubleshooting:")
    print("   1. Check API key at https://aistudio.google.com/app/apikey")
    print("   2. Make sure Gemini API is enabled")
    print("   3. Try creating a new API key")
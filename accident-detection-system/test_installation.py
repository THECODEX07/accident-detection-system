#!/usr/bin/env python3
"""
Test script to verify installation of the Accident Detection System
"""

import sys
import importlib
from pathlib import Path

def test_imports():
    """Test if all required packages can be imported"""
    print("Testing package imports...")
    
    required_packages = [
        'streamlit',
        'torch',
        'torchvision',
        'ultralytics',
        'opencv-python',
        'numpy',
        'pandas',
        'plotly',
        'sqlalchemy',
        'twilio',
        'loguru',
        'pydantic',
        'dotenv'
    ]
    
    failed_imports = []
    
    for package in required_packages:
        try:
            # Handle package name differences
            if package == 'opencv-python':
                importlib.import_module('cv2')
            else:
                importlib.import_module(package.replace('-', '_'))
            print(f"✅ {package}")
        except ImportError as e:
            print(f"❌ {package}: {e}")
            failed_imports.append(package)
    
    if failed_imports:
        print(f"\n❌ Failed to import: {', '.join(failed_imports)}")
        return False
    else:
        print("\n✅ All packages imported successfully!")
        return True

def test_local_modules():
    """Test if local modules can be imported"""
    print("\nTesting local module imports...")
    
    local_modules = [
        'config.settings',
        'utils.database',
        'utils.alert_system',
        'utils.video_processor',
        'models.yolo_detector',
        'models.lstm_detector',
        'models.motion_tracker',
        'dashboard.pages.live_detection',
        'dashboard.pages.history',
        'dashboard.pages.settings'
    ]
    
    failed_imports = []
    
    for module in local_modules:
        try:
            importlib.import_module(module)
            print(f"✅ {module}")
        except ImportError as e:
            print(f"❌ {module}: {e}")
            failed_imports.append(module)
    
    if failed_imports:
        print(f"\n❌ Failed to import local modules: {', '.join(failed_imports)}")
        return False
    else:
        print("\n✅ All local modules imported successfully!")
        return True

def test_directories():
    """Test if required directories exist"""
    print("\nTesting directory structure...")
    
    required_dirs = [
        'config',
        'models',
        'utils',
        'dashboard',
        'dashboard/pages',
        'dashboard/components',
        'data',
        'data/models',
        'data/samples',
        'logs'
    ]
    
    missing_dirs = []
    
    for dir_path in required_dirs:
        if Path(dir_path).exists():
            print(f"✅ {dir_path}")
        else:
            print(f"❌ {dir_path}")
            missing_dirs.append(dir_path)
    
    if missing_dirs:
        print(f"\n❌ Missing directories: {', '.join(missing_dirs)}")
        return False
    else:
        print("\n✅ All directories exist!")
        return True

def test_files():
    """Test if required files exist"""
    print("\nTesting required files...")
    
    required_files = [
        'app.py',
        'requirements.txt',
        'README.md',
        'Dockerfile',
        'docker-compose.yml',
        'config/settings.py',
        'utils/database.py',
        'utils/alert_system.py',
        'utils/video_processor.py',
        'models/yolo_detector.py',
        'models/lstm_detector.py',
        'models/motion_tracker.py',
        'dashboard/pages/live_detection.py',
        'dashboard/pages/history.py',
        'dashboard/pages/settings.py'
    ]
    
    missing_files = []
    
    for file_path in required_files:
        if Path(file_path).exists():
            print(f"✅ {file_path}")
        else:
            print(f"❌ {file_path}")
            missing_files.append(file_path)
    
    if missing_files:
        print(f"\n❌ Missing files: {', '.join(missing_files)}")
        return False
    else:
        print("\n✅ All required files exist!")
        return True

def test_basic_functionality():
    """Test basic functionality"""
    print("\nTesting basic functionality...")
    
    try:
        # Test settings
        from config.settings import Settings
        settings = Settings()
        print("✅ Settings loaded")
        
        # Test database
        from utils.database import DatabaseManager
        db = DatabaseManager()
        print("✅ Database initialized")
        
        # Test alert system
        from utils.alert_system import AlertSystem
        alert_config = settings.get_alert_config()
        alert_system = AlertSystem(alert_config)
        print("✅ Alert system initialized")
        
        print("\n✅ Basic functionality tests passed!")
        return True
        
    except Exception as e:
        print(f"\n❌ Basic functionality test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🚨 Accident Detection System - Installation Test")
    print("=" * 50)
    
    tests = [
        ("Package Imports", test_imports),
        ("Local Modules", test_local_modules),
        ("Directory Structure", test_directories),
        ("Required Files", test_files),
        ("Basic Functionality", test_basic_functionality)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{test_name}:")
        print("-" * 30)
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ Test failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 50)
    print("TEST SUMMARY")
    print("=" * 50)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! The system is ready to use.")
        print("\nTo start the application, run:")
        print("  streamlit run app.py")
        print("\nOr using Docker:")
        print("  docker-compose up --build")
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please check the errors above.")
        sys.exit(1)

if __name__ == "__main__":
    main()

import time
import os
import glob

def check_rf_progress():
    print('=== RF LOMO Evaluation Progress Monitor ===')
    print('Checking every 30 seconds...')
    print('Press Ctrl+C to stop monitoring')
    print()
    
    while True:
        try:
            # Count RF files
            rf_files = glob.glob('outputs/lomo/metrics_by_week_rf_*.csv')
            
            current_time = time.strftime('%H:%M:%S')
            print(f'[{current_time}] Found {len(rf_files)} RF files:')
            
            for file in sorted(rf_files):
                # Get file size to estimate completion
                size = os.path.getsize(file)
                file_name = os.path.basename(file)
                
                # Estimate progress based on file size
                if size < 300:  # Small file = only week 2
                    status = 'Week 2 only'
                elif size < 800:  # Medium file = partial weeks
                    status = 'Partial weeks'
                elif size > 1400:  # Large file = complete weeks 2-12
                    status = 'Complete (weeks 2-12)'
                else:
                    status = f'{size} bytes'
                
                print(f'  - {file_name}: {status}')
            
            print()
            
            # Check if all 4 folds are complete
            complete_files = [f for f in rf_files if os.path.getsize(f) > 1400]
            if len(complete_files) >= 4:
                print('🎉 ALL RF FOLDS COMPLETED!')
                break
            else:
                print(f'⏳ Progress: {len(complete_files)}/4 folds completed')
                print(f'📊 Remaining: {4 - len(complete_files)} folds')
            
            print('-' * 50)
            time.sleep(30)  # Wait 30 seconds
            
        except KeyboardInterrupt:
            print()
            print('Monitoring stopped by user.')
            break
        except Exception as e:
            print(f'Error: {e}')
            time.sleep(5)

if __name__ == '__main__':
    check_rf_progress()

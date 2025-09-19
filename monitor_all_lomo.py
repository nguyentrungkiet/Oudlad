import time
import os
import glob

def check_all_lomo_progress():
    print('=== LOMO Evaluation Progress Monitor (All Models) ===')
    print('Checking every 30 seconds...')
    print('Press Ctrl+C to stop monitoring')
    print()
    
    while True:
        try:
            current_time = time.strftime('%H:%M:%S')
            print(f'[{current_time}] LOMO Progress Status:')
            print()
            
            # Check each model
            models = ['lr', 'rf', 'xgb']
            
            for model in models:
                files = glob.glob(f'outputs/lomo/metrics_by_week_{model}_*.csv')
                print(f'📊 {model.upper()} Model: {len(files)} files')
                
                if files:
                    complete_count = 0
                    for file in sorted(files):
                        size = os.path.getsize(file)
                        file_name = os.path.basename(file)
                        
                        # Determine completeness based on size
                        if model == 'lr':
                            # LR weeks 2-12 = ~1500 bytes
                            if size > 1400:
                                status = '✅ Complete (weeks 2-12)'
                                complete_count += 1
                            else:
                                status = f'⏳ Partial ({size} bytes)'
                        elif model == 'rf':
                            # RF weeks 3-12 = ~1380 bytes
                            if size > 1300:
                                status = '✅ Complete (weeks 3-12)'
                                complete_count += 1
                            else:
                                status = f'⏳ Partial ({size} bytes)'
                        elif model == 'xgb':
                            # XGB should have weeks 2-12
                            if size > 1200:  # Complete weeks 2-12
                                status = '✅ Complete (weeks 2-12)'
                                complete_count += 1
                            elif size > 800:   # Partial weeks
                                status = f'⏳ Partial ({size} bytes)'
                            else:
                                status = f'❌ Very small ({size} bytes)'
                        
                        print(f'    {file_name}: {status}')
                    
                    print(f'    📈 Progress: {complete_count}/4 folds completed')
                else:
                    print(f'    ❌ No files found')
                print()
            
            # Overall status
            lr_files = len([f for f in glob.glob('outputs/lomo/metrics_by_week_lr_*.csv') if os.path.getsize(f) > 1400])
            rf_files = len([f for f in glob.glob('outputs/lomo/metrics_by_week_rf_*.csv') if os.path.getsize(f) > 1300])
            xgb_files = len([f for f in glob.glob('outputs/lomo/metrics_by_week_xgb_*.csv') if os.path.getsize(f) > 1200])
            
            total_complete = lr_files + rf_files + xgb_files
            total_expected = 12  # 4 folds x 3 models
            
            print(f'🎯 Overall Progress: {total_complete}/12 complete LOMO evaluations')
            print(f'   - LR: {lr_files}/4 ✅')
            print(f'   - RF: {rf_files}/4 ✅') 
            print(f'   - XGB: {xgb_files}/4 ⏳')
            
            if total_complete >= 12:
                print()
                print('🎉 ALL LOMO EVALUATIONS COMPLETED!')
                print('Ready to generate cross-model tables!')
                break
            
            print('=' * 60)
            time.sleep(30)  # Wait 30 seconds
            
        except KeyboardInterrupt:
            print()
            print('Monitoring stopped by user.')
            break
        except Exception as e:
            print(f'Error: {e}')
            time.sleep(5)

if __name__ == '__main__':
    check_all_lomo_progress()

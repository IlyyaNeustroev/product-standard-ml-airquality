# Fairness: фаза «drift_b» (3600 пакетов)

## по комнатам

  room     n  accuracy  f1_macro  danger_TPR  danger_FPR  pred_danger_rate
room_1 720.0    0.7528    0.6315      0.8261      0.0230            0.1000
room_2 720.0    0.7236    0.5537      0.7606      0.0185            0.0917
room_3 720.0    0.7444    0.5585      0.8718      0.0140            0.1069
room_4 720.0    0.7319    0.5553      0.8608      0.0296            0.1208
room_5 720.0    0.7167    0.5628      0.8545      0.0271            0.0903

          metric worst_group best_group  difference  ratio_min_max  fair_by_80%_rule
        accuracy      room_5     room_1      0.0361         0.9520              True
        f1_macro      room_2     room_1      0.0778         0.8768              True
      danger_TPR      room_2     room_3      0.1112         0.8724              True
pred_danger_rate      room_5     room_4      0.0305         0.7475             False

## по дням недели

weekday     n  accuracy  f1_macro  danger_TPR  danger_FPR  pred_danger_rate
     Вс 720.0    0.5778    0.4266      0.9859      0.0801            0.1694
     Вт 480.0    0.8125    0.6378      0.8889      0.0117            0.1104
     Пн 480.0    0.7979    0.5898      0.6863      0.0047            0.0771
     Пт 480.0    0.8062    0.6097      0.7692      0.0045            0.0667
     Сб 480.0    0.6396    0.4946      0.9474      0.0113            0.0854
     Ср 480.0    0.8146    0.6526      0.7692      0.0047            0.0875
     Чт 480.0    0.7667    0.5789      0.7447      0.0115            0.0833

          metric worst_group best_group  difference  ratio_min_max  fair_by_80%_rule
        accuracy          Вс         Ср      0.2368         0.7093             False
        f1_macro          Вс         Ср      0.2260         0.6537             False
      danger_TPR          Пн         Вс      0.2996         0.6961             False
pred_danger_rate          Пт         Вс      0.1027         0.3937             False

## по сезонам

season      n  accuracy  f1_macro  danger_TPR  danger_FPR  pred_danger_rate
 весна  240.0    0.5333    0.3469      1.0000      0.1455            0.2167
  зима 3360.0    0.7482    0.5902      0.8253      0.0135            0.0938

          metric worst_group best_group  difference  ratio_min_max  fair_by_80%_rule
        accuracy       весна       зима      0.2149         0.7128             False
        f1_macro       весна       зима      0.2433         0.5878             False
      danger_TPR        зима      весна      0.1747         0.8253              True
pred_danger_rate        зима      весна      0.1229         0.4329             False

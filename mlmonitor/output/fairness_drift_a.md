# Fairness: фаза «drift_a» (3600 пакетов)

## по комнатам

  room     n  accuracy  f1_macro  danger_TPR  danger_FPR  pred_danger_rate
room_1 720.0    0.6569    0.7125      0.8246      0.0152            0.5278
room_2 720.0    0.6569    0.7162      0.8050      0.0036            0.4944
room_3 720.0    0.6722    0.7198      0.8119      0.0037            0.5111
room_4 720.0    0.6667    0.7232      0.8188      0.0070            0.4986
room_5 720.0    0.6500    0.7113      0.8009      0.0035            0.4875

          metric worst_group best_group  difference  ratio_min_max  fair_by_80%_rule
        accuracy      room_5     room_3      0.0222         0.9670              True
        f1_macro      room_5     room_4      0.0119         0.9835              True
      danger_TPR      room_5     room_1      0.0237         0.9713              True
pred_danger_rate      room_5     room_1      0.0403         0.9236              True

## по дням недели

weekday     n  accuracy  f1_macro  danger_TPR  danger_FPR  pred_danger_rate
     Вс 480.0    0.7812    0.6371      0.9836      0.0171            0.6312
     Вт 480.0    0.6604    0.7374      0.7024      0.0105            0.4271
     Пн 480.0    0.6104    0.6955      0.7129      0.0056            0.4521
     Пт 480.0    0.6833    0.7452      0.7616      0.0050            0.4479
     Сб 720.0    0.6319    0.6542      0.9387      0.0076            0.5986
     Ср 480.0    0.6521    0.7264      0.7535      0.0000            0.4521
     Чт 480.0    0.6188    0.7081      0.7559      0.0000            0.4708

          metric worst_group best_group  difference  ratio_min_max  fair_by_80%_rule
        accuracy          Пн         Вс      0.1708         0.7814             False
        f1_macro          Вс         Пт      0.1081         0.8549              True
      danger_TPR          Вт         Вс      0.2812         0.7141             False
pred_danger_rate          Вт         Вс      0.2041         0.6766             False

## по сезонам

season      n  accuracy  f1_macro  danger_TPR  danger_FPR  pred_danger_rate
  зима 3600.0    0.6606    0.7179      0.8123      0.0065            0.5039

          metric worst_group best_group  difference  ratio_min_max  fair_by_80%_rule
        accuracy        зима       зима         0.0            1.0              True
        f1_macro        зима       зима         0.0            1.0              True
      danger_TPR        зима       зима         0.0            1.0              True
pred_danger_rate        зима       зима         0.0            1.0              True

# Fairness: фаза «normal» (7200 пакетов)

## по комнатам

  room      n  accuracy  f1_macro  danger_TPR  danger_FPR  pred_danger_rate
room_1 1440.0    0.8215    0.7548      0.7376      0.0069            0.0785
room_2 1440.0    0.8403    0.7856      0.6966      0.0046            0.0743
room_3 1440.0    0.8146    0.7345      0.6512      0.0069            0.0646
room_4 1440.0    0.8250    0.7623      0.6594      0.0100            0.0722
room_5 1440.0    0.8326    0.7670      0.6419      0.0070            0.0722

          metric worst_group best_group  difference  ratio_min_max  fair_by_80%_rule
        accuracy      room_3     room_2      0.0257         0.9694              True
        f1_macro      room_3     room_2      0.0511         0.9350              True
      danger_TPR      room_5     room_1      0.0957         0.8703              True
pred_danger_rate      room_3     room_1      0.0139         0.8229              True

## по дням недели

weekday      n  accuracy  f1_macro  danger_TPR  danger_FPR  pred_danger_rate
     Вс  960.0    0.7031    0.6899      0.9560      0.0115            0.1010
     Вт  960.0    0.8615    0.7425      0.5000      0.0046            0.0521
     Пн  960.0    0.8531    0.7353      0.5766      0.0035            0.0698
     Пт 1200.0    0.8717    0.7501      0.6408      0.0055            0.0600
     Сб  960.0    0.7406    0.7333      0.8750      0.0104            0.0969
     Ср  960.0    0.8646    0.7711      0.5714      0.0058            0.0635
     Чт 1200.0    0.8708    0.7817      0.6545      0.0083            0.0675

          metric worst_group best_group  difference  ratio_min_max  fair_by_80%_rule
        accuracy          Вс         Пт      0.1686         0.8066              True
        f1_macro          Вс         Чт      0.0918         0.8826              True
      danger_TPR          Вт         Вс      0.4560         0.5230             False
pred_danger_rate          Вт         Вс      0.0489         0.5158             False

## по сезонам

season      n  accuracy  f1_macro  danger_TPR  danger_FPR  pred_danger_rate
  зима 7200.0    0.8268    0.7608      0.6776      0.0071            0.0724

          metric worst_group best_group  difference  ratio_min_max  fair_by_80%_rule
        accuracy        зима       зима         0.0            1.0              True
        f1_macro        зима       зима         0.0            1.0              True
      danger_TPR        зима       зима         0.0            1.0              True
pred_danger_rate        зима       зима         0.0            1.0              True

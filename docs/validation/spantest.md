# Differences from spantest

spantest's `span_f1` does not equal its own `span_grs`, although the two statistics are algebraically identical. Its `span_f2` and `span_hk` differ from the exact Wilks-lambda forms here by 0.003% to 2%. Its `span_km` fails to reject on data where adding the test assets cuts the minimum-variance portfolio's variance by 75%. aptests follows Kan and Zhou (2012) and Kempf and Memmel (2006), and the exact-size simulations above check those forms.

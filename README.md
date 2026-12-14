# wifi-ap-selection

A Wi-Fi client in range of several access points commonly joins the one with
the strongest signal. The throughput it then gets depends on channel
contention, competing stations, transmission rates, retries and the airtime of
neighbouring networks, which signal strength reflects poorly. This project asks
whether a client can choose the AP that will give it the most throughput using
only what its radio passively hears before it associates.

The data come from ns-3 simulations of multi-AP deployments. Each scan is one
deployment with the client at one position: it records what the client's radio
hears, then joins one AP it can hear and measures the throughput.

The problem, the simulator and the results are described in
[the report](report/v1_report/simulator_v1_ieee.pdf).

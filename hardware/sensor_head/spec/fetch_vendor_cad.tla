---- MODULE fetch_vendor_cad ----
VARIABLES target, fetched, pc, before

States == {"none", "stale", "good"}

Init ==
    /\ target \in States
    /\ before = target
    /\ fetched = "none"
    /\ pc = "start"

Start ==
    /\ pc = "start"
    /\ pc' = IF target = "good" THEN "done" ELSE "download"
    /\ UNCHANGED <<target, fetched, before>>

Download ==
    /\ pc = "download"
    /\ fetched' \in {"good", "bad"}
    /\ pc' = "check"
    /\ UNCHANGED <<target, before>>

Check ==
    /\ pc = "check"
    /\ IF fetched = "good"
          THEN /\ target' = fetched
               /\ pc' = "done"
          ELSE /\ target' = target
               /\ pc' = "refused"
    /\ UNCHANGED <<fetched, before>>

Done == pc \in {"done", "refused"} /\ UNCHANGED <<target, fetched, pc, before>>

Next == Start \/ Download \/ Check \/ Done

Spec == Init /\ [][Next]_<<target, fetched, pc, before>>

NeverPublishesBadBytes == target # "bad"
DoneHoldsRecordedBytes == pc = "done" => target = "good"
RefusalKeepsTarget == pc = "refused" => target = before
====

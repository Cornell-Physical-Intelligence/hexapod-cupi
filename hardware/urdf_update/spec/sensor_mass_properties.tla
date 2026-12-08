---- MODULE sensor_mass_properties ----
VARIABLES file, checked, pc

Parts == {"lidar", "camera"}

Init ==
    /\ file \in {"none", "previous"}
    /\ checked = [p \in Parts |-> "pending"]
    /\ pc = "check"

Check(p) ==
    /\ pc = "check"
    /\ checked[p] = "pending"
    /\ \E r \in {"fits", "misses"} : checked' = [checked EXCEPT ![p] = r]
    /\ UNCHANGED <<file, pc>>

Decide ==
    /\ pc = "check"
    /\ \A p \in Parts : checked[p] # "pending"
    /\ IF \A p \in Parts : checked[p] = "fits"
          THEN /\ file' = "new"
               /\ pc' = "written"
          ELSE /\ file' = file
               /\ pc' = "refused"
    /\ UNCHANGED checked

Halt == pc \in {"written", "refused"} /\ UNCHANGED <<file, checked, pc>>

Next == Decide \/ Halt \/ \E p \in Parts : Check(p)

Spec == Init /\ [][Next]_<<file, checked, pc>>

NewOnlyWhenEveryPartFits == file = "new" => \A p \in Parts : checked[p] = "fits"
RefusalKeepsFile == pc = "refused" => file # "new"
====

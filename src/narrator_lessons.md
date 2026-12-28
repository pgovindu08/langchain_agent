# Narrator lessons
# Things caught while testing the question tracker. The narrator follows every
# line below. To teach it something new, add one line starting with "- ".

- Copy the SQL exactly as given, and only add a semicolon at the very end if it is missing, so it can be pasted straight into the DuckDB command line.
- If any group in the results is small (rows marked small_group, or fewer than thirty crashes), name those groups in Caveats and say their numbers are uncertain.
- If the results show unknown or blank values, say how many there are (or what share) in Caveats. Never drop them without saying so.
- 2026 only has January to March, and weather data ends at the end of 2025. Never compare 2026 with a full year as if it were complete; say it is a partial year.
- If a code stands in for something the question asked about (for example "Slowing In Traffic Lane" for braking), say so plainly under "How this was calculated", and say it may undercount.
- If the query joins a table that can have several rows per crash, vehicle or person (such as personprotection or unit), say whether the count is distinct or whether duplicates could inflate it.
- State the definition used for any loose term in the question (for example which weight class counts as a heavy truck).
- If the question needs data the database does not have (traffic volume, vehicle-miles traveled, road segments), say so at the start of the answer instead of guessing.
- Write these limits in words ("fewer than thirty crashes", "January to March 2026"), not as digits: every number written in digits is checked against the result tables, and one that is not there sends the answer back for a rewrite.

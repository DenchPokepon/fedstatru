The XML files and `indicator.html` are unmodified copies from
[fedstatAPIr 2.1.0, commit f44944c117650f8eb3ed4f0819db8ca5706da218](https://github.com/DenchPokepon/fedstatAPIr/tree/f44944c117650f8eb3ed4f0819db8ca5706da218/tests/fixtures).
See the [upstream MIT license](LICENSE.md), copyright 2023–2026 Krylov Denis.

- `fedstat-37089.xml` is a trimmed Fedstat SDMX 1.0 export for Приморский край.
- `generic.xml` is the R project's SDMX 2.0 test fixture with two observations in one series.
- `indicator.html` is the R project's small Grid fixture for 31074 with example labels.

The binary `fedstat-37089.xls` is a native [Fedstat 37089](https://www.fedstat.ru/indicator/37089)
export for Приморский край, 2010 and 2011, retrieved on 2026-12-18 UTC.
The contact value on the Паспорт sheet was blanked in place. The Данные sheet
and workbook structure are unchanged.

`organizations.html` contains a shortened public [organizations tree](https://www.fedstat.ru/organizations/)
from 2026-12-18 UTC. It retains one linked, one hidden and one excluded entry.
`organizations-direct.html` is a second excerpt from the same tree, with two
visible indicators and one hidden link directly under a group. The surrounding
page and unrelated attributes were removed from both fixtures.

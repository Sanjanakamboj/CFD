# Reference data

Nothing in this folder is a result of this project. All values and curves are
**published data from other authors**, used only for comparison.

## `reference_values.json`: tabulated scalar values

Most values were read from **Table I** (p. 085109-5) and **Table II** (p. 085109-14) of

> O. Lehmkuhl, I. Rodríguez, R. Borrell & A. Oliva (2013). Low-frequency unsteadiness in
> the vortex formation region of a circular cylinder. *Phys. Fluids* 25, 085109.
> doi:10.1063/1.4818641

That table compiles the DNS, LES and experimental values listed below. The originals of
Ma et al., Parnaudeau et al., Kravchenko & Moin, Breuer and Norberg were **not** re-read for
this project, so their values are quoted *as tabulated by Lehmkuhl et al. (2013)*.

| Key | Reference | Type | Values used |
|---|---|---|---|
| `lehmkuhl2013` | Lehmkuhl et al. (2013), above. Spanwise extent πD, 858 shedding cycles | DNS | St, C_D, C_pb, L_r/D, θ_sep (Table I); U_min and peak Reynolds stresses (Table II) |
| `ma2000_I`, `ma2000_II` | X. Ma, G.-S. Karamanos & G. E. Karniadakis (2000). Dynamics and low-dimensionality of a turbulent near wake. *J. Fluid Mech.* 410, 29–65. doi:10.1017/S0022112099007934. Case I: Lz = 2πD; Case II: Lz = πD | DNS | via Lehmkuhl Table I |
| `dong2006` | S. Dong, G. E. Karniadakis, A. Ekmekci & D. Rockwell (2006). A combined direct numerical simulation–particle image velocimetry study of the turbulent near wake. *J. Fluid Mech.* 569, 185–207. doi:10.1017/S0022112006002606 | DNS (Lz = πD) | −C_pb = 0.88 (p. 188), U_min = −0.291 (p. 193), L_r/D = 1.36 (p. 194) |
| `parnaudeau2008` | P. Parnaudeau, J. Carlier, D. Heitz & E. Lamballais (2008). Experimental and numerical studies of the flow over a circular cylinder at Reynolds number 3900. *Phys. Fluids* 20, 085101. doi:10.1063/1.2957018 | PIV + hot-wire | St, L_r/D via Lehmkuhl Table I |
| `km2000` | A. G. Kravchenko & P. Moin (2000). Numerical studies of flow over a circular cylinder at Re_D = 3900. *Phys. Fluids* 12, 403–417. doi:10.1063/1.870318 | LES (Lz = πD) | via Lehmkuhl Table I |
| `breuer1998` | M. Breuer (1998). Large eddy simulation of the subcritical flow past a circular cylinder: numerical and modeling aspects. *Int. J. Numer. Meth. Fluids* 28, 1281–1302 | LES (Lz = πD) | via Lehmkuhl Table I |
| `norberg` | C. Norberg (1987). Effects of Reynolds number and a low-intensity freestream turbulence on the flow around a circular cylinder. Publ. 87/2, Chalmers Univ. of Technology. Values at Re = 4020 | experiment | C_D, C_pb via Lehmkuhl Table I footnote a |
| `lourenco_shih` | L. M. Lourenco & C. Shih (1993). Unpublished PIV data, as summarised by R. Mittal (1995), *CTR Annual Research Briefs*, 107–116 | experiment | C_D, C_pb, θ_sep via Lehmkuhl Table I footnote b |

Caveats from the literature:
- The near wake at Re = 3900 is bimodal (Lehmkuhl et al. 2013). Short averages can give a
  short ("mode H", L_r/D ≈ 1.26) or long ("mode L", L_r/D ≈ 1.55) recirculation bubble.
  Published L_r/D therefore ranges from 1.12 to 1.66.
- The mean streamwise profile at x/D = 1.06 is U-shaped in some studies and V-shaped in
  others. This depends on the spanwise extent, background disturbances and averaging time.
- No verified reference value of the RMS lift coefficient at Re = 3900 was found, so C_L'
  is reported without a reference.

## `digitised/`: reference curves

| File | Content | Origin | Licence |
|---|---|---|---|
| `Parnaudeau2008_centerline_u.csv` | Mean streamwise velocity on the wake centreline, PIV of Parnaudeau et al. (2008); x measured from the cylinder centre | Digitised from the published figure by Z. Zhang et al. (2026), *Turbulent wakes behind nine bluff-body shapes from direct numerical simulation and particle image velocimetry*, Harvard Dataverse, doi:10.7910/DVN/4POHU5, file `validation_re3900/reference/Parnaudeau2008_centerline_u.csv` | CC BY 4.0 |
| `Parnaudeau2008_u_profile_x1.06.csv` | Mean streamwise velocity profile at x/D = 1.06, PIV of Parnaudeau et al. (2008) | Same dataset, file `validation_re3900/reference/Parnaudeau2008_u_profile_x1.06.csv` | CC BY 4.0 |

Both files were downloaded on 19 Dec 2026, unchanged apart from converting CRLF line endings to LF.
They are third-party digitisations, with a stated reading uncertainty of 1–2 % of the axis range.

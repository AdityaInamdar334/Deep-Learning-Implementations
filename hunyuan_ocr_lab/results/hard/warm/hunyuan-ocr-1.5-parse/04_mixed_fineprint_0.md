1. Complexity and Convergence: The fused block-sparse operator runs in $ \mathrm{O}(n \log n) $ time with learning rate $ \mathrm{l} r = 1 \mathrm{e}-4 $, stability constant $ \mathrm{e} \mathrm{p} s = 1 \mathrm{e}-7 $, and $ \mathrm{L} = 12 $ layers.
2. Reference Formula: $ \operatorname{L o s t} ( x, y )=\left(-\sum_{k} y_{k} * \log (\operatorname{so f t m a x} ( z_{k}))+0.01 * \left\|W\right\|_ {2} ^ {2} $
3. Configuration Snippet:
$ \operatorname{def} \ \operatorname{c o n f i g u e} _ \operatorname{k e n o r} ( l a y e r s=1 2, \mathrm{e} p s=1 \mathrm{e}-7): $
$ \operatorname{r e t u r n} \ \operatorname{d i c t} ( \mathrm{d t y p e}=\text{ 'b f l o u t} 1 6', \operatorname{l} r=1 \mathrm{e}-4, \operatorname{c l i p} _ \operatorname{n o r m}=1.0) $
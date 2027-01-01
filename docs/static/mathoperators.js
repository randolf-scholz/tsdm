// MathJax counterpart of the LaTeX package `mathoperators`.
// SEE: https://github.com/randolf-scholz/latex-mathoperators
//
// Load this file as "[mathoperators]/mathoperators.js", with `loader.paths.mathoperators`
// set to its directory, and add "mathoperators" to `tex.packages`.
// Requires the `ams` and `mathtools` packages.
// Entries in `tex.macros` take precedence over the definitions in this file.
(() => {
    const {Configuration} = MathJax._.input.tex.Configuration;
    const {CommandMap, DelimiterMap} = MathJax._.input.tex.TokenMap;
    const {Macro} = MathJax._.input.tex.base.BaseMethods.default;
    const ParseMethods = MathJax._.input.tex.ParseMethods.default;

    /**
     * Parse ``\\dv^n[f]{x}``, ``\\pdv^n[f]{x}``, and ``\\fdv^n[f]{x}``, where ``^n`` and ``[f]`` are optional.
     *
     * MathJax lacks ``\\NewDocumentCommand``, so this ports the ``e{^} o m`` signature by hand.
     *
     * @param {object} parser - MathJax TexParser
     * @param {string} name - Name of the macro being parsed
     * @param {string} op - TeX code of the differential operator
     */
    const parseDerivative = (parser, name, op) => {
        let power = "";
        if (parser.GetNext() === "^") {
            parser.i++;  // skip the ^
            power = `^{${parser.GetArgument(name)}}\\!`;
        }
        const numerator = parser.GetBrackets(name, "");
        const denominator = parser.GetArgument(name);
        const tex = `\\frac{${op}${power} ${numerator}}{${op} ${denominator}${power}}`;
        // Substitute the expansion into the input, like MathJax does for macros.
        parser.string = tex + parser.string.slice(parser.i);
        parser.i = 0;
    };

    new CommandMap("mathoperators", {
        // --- delimiters ---
        "?": [Macro, "\\mathrel{\\texttt{?}}"],  // where operator shorthand
        Middle: [Macro, "\\mathrel{}\\middle#1\\mathrel{}", 1],  // middle delimiter for relations
        abs: [Macro, "\\left\\lvert #1\\right\\rvert", 1],  // |x|
        bra: [Macro, "\\left\\langle #1 \\right\\rvert", 1],  // ⟨x| bra vector
        braket: [Macro, "\\left\\langle #1 \\middle\\vert #2 \\right\\rangle", 2],  // ⟨x|y⟩ braket
        ceil: [Macro, "\\left\\lceil #1 \\right\\rceil", 1],  // ⌈x⌉
        dyad: [Macro, "\\left\\lvert #1 \\middle\\rangle\\middle\\langle #2 \\right\\rvert", 2],  // |x⟩⟨y| dyadic product
        eval: [Macro, "\\left.#1\\right\\rvert", 1],  // evaluate at, e.g. \\eval{f}_{x=0}
        floor: [Macro, "\\left\\lfloor #1 \\right\\rfloor", 1], // ⌊x⌋
        gen: [Macro, "\\left\\langle #1 \\right\\rangle", 1],  // ⟨x⟩ inner product, generated group, …
        innerp: [Macro, "\\left\\langle #1 \\middle\\vert #2 \\right\\rangle", 2],  // ⟨x|y⟩ inner product
        iverson: [Macro, "\\left⟦ #1 \\right⟧", 1],  // ⟦x⟧ Iverson bracket
        ket: [Macro, "\\left\\lvert #1 \\right\\rangle", 1],  // |x⟩ ket vector
        ketbra: [Macro, "\\left\\lvert #1 \\middle\\rangle\\middle\\langle #2 \\right\\rvert", 2],  // |x⟩⟨y| ketbra
        norm: [Macro, "\\left\\lVert #1\\right\\rVert", 1], // ‖x‖
        outerp: [Macro, "\\left\\lvert #1 \\middle\\rangle\\middle\\langle #2 \\right\\rvert", 2],  // |x⟩⟨y| outer product
        pfrac: [Macro, "\\left(\\frac{#1}{#2}\\right)", 2],  // parenthesised fraction
        ptfrac: [Macro, "\\left(\\tfrac{#1}{#2}\\right)", 2],  // parenthesised fraction (text style)
        set: [Macro, "\\left\\{ #1 \\right\\}", 1],  // {x}
        seq: [Macro, "\\left( #1 \\right)", 1],  // (x)
        ternary: [Macro, "\\left⟦ #1 \\? #2 : #3 \\right⟧", 3],  // ⟦p ? x : y⟧ ternary operator
        tuple: [Macro, "\\left( #1 \\right)", 1],  // (x)

        // --- embellishments ---
        Bar: [Macro, "\\overline{#1}", 1],
        Hat: [Macro, "\\widehat{#1}", 1],
        Tilde: [Macro, "\\widetilde{#1}", 1],
        Vec: [Macro, "\\overrightarrow{#1}", 1],

        // --- misc operators ---
        argdot: [Macro, "{}\\cdot{}"],  // argument placeholder, e.g. f(⋅)
        by: [Macro, "\\tag*{$\\triangleright$ #1}", 1],  // annotate an equation line, e.g. \\by{Fubini}
        defiff: [Macro, "\\mathrel{\\overset{\\mathclap{\\scriptscriptstyle\\mathsf{def}}}{\\iff}}"],  // definition iff
        opn: [Macro, "\\operatorname{#1}", 1],  // ad-hoc operator name
        qq: [Macro, "\\quad\\text{#1}\\quad", 1],  // text with surrounding space

        // --- constants ---
        EOF: [Macro, "\\mathord{\\mathtt{EOF}}"],  // end of file
        EPS: [Macro, "\\mathord{\\mathtt{Eps}}"],  // machine epsilon
        False: [Macro, "\\mathord{\\mathtt{False}}"],
        Inf: [Macro, "\\mathord{\\mathtt{Inf}}"],  // infinity
        NA: [Macro, "\\mathord{\\mathtt{NA}}"],  // not available
        NaN: [Macro, "\\mathord{\\mathtt{NaN}}"],  // not a number
        NaT: [Macro, "\\mathord{\\mathtt{NaT}}"],  // not a time
        Null: [Macro, "\\mathord{\\mathtt{Null}}"],  // null value / pointer
        OOM: [Macro, "\\mathord{\\mathtt{OOM}}"],  // out of memory
        RNG: [Macro, "\\mathord{\\mathtt{RNG}}"],  // random number generator
        True: [Macro, "\\mathord{\\mathtt{True}}"],
        ULP: [Macro, "\\mathord{\\mathtt{ULP}}"],  // unit in the last place
        // aliases
        false: [Macro, "\\False"],
        nan: [Macro, "\\NaN"],
        nat: [Macro, "\\NaT"],
        true: [Macro, "\\True"],

        // --- linear algebra ---
        Span: [Macro, "\\operatorname{span}"],  // linear span; \\span is a TeX primitive
        adj: [Macro, "\\operatorname{adj}"],  // adjugate matrix
        asym: [Macro, "\\operatorname{skew}"],  // skew-symmetric part (\\skew is already defined by MathJax)
        chol: [Macro, "\\operatorname{chol}"],  // cholesky decomposition
        diag: [Macro, "\\operatorname{diag}"],  // diagonal of matrix or vector
        eig: [Macro, "\\operatorname{eig}"],  // eigendecomposition
        im: [Macro, "\\operatorname{im}"],  // image (not to be confused with \\Im, the imaginary part)
        // ker: [Macro, "\\operatorname{ker}"],  // kernel (already defined by MathJax)
        nullity: [Macro, "\\operatorname{nullity}"],  // dimension of the kernel
        orth: [Macro, "\\operatorname{orth}"],  // orthonormal basis of the column space
        proj: [Macro, "\\operatorname{proj}"],  // projection operator
        qr: [Macro, "\\operatorname{qr}"],  // QR decomposition
        rank: [Macro, "\\operatorname{rank}"],
        schur: [Macro, "\\operatorname{schur}"],  // Schur decomposition
        spec: [Macro, "\\operatorname{spec}"],  // spectrum
        svd: [Macro, "\\operatorname{svd}"],  // singular value decomposition
        sym: [Macro, "\\operatorname{sym}"],  // symmetric part
        tr: [Macro, "\\operatorname{tr}"],  // trace
        trace: [Macro, "\\operatorname{trace}"],  // trace (spelled out)
        tril: [Macro, "\\operatorname{tril}"],  // lower triangular
        triu: [Macro, "\\operatorname{triu}"],  // upper triangular

        // --- arrays ---
        argsort: [Macro, "\\operatorname{argsort}"],  // indices that sort an array
        concat: [Macro, "\\operatorname{concat}"],  // concatenation of arrays
        cumsum: [Macro, "\\operatorname{cumsum}"],  // cumulative sum
        diff: [Macro, "\\operatorname{diff}"],  // differences of consecutive elements
        flatten: [Macro, "\\operatorname{flatten}"],  // flatten to a one-dimensional array
        len: [Macro, "\\operatorname{len}"],  // length of a sequence
        onehot: [Macro, "\\operatorname{onehot}"],  // one-hot encoding, onehot(k)ᵢ = ⟦i=k⟧
        pad: [Macro, "\\operatorname{pad}"],  // padding
        sort: [Macro, "\\operatorname{sort}"],  // sorted array
        stack: [Macro, "\\operatorname{stack}"],  // join arrays along a new axis
        unique: [Macro, "\\operatorname{unique}"],  // unique elements
        where: [Macro, "\\operatorname{where}"],  // elementwise selection, where(p, x, y)ᵢ = ⟦pᵢ ? xᵢ : yᵢ⟧

        // --- maps ---
        aff: [Macro, "\\operatorname{aff}"],  // affine hull
        card: [Macro, "\\operatorname{card}"],  // cardinality
        charK: [Macro, "\\operatorname{char}"],  // field characteristic
        codom: [Macro, "\\operatorname{codom}"],  // codomain
        cone: [Macro, "\\operatorname{cone}"],  // conical hull
        conv: [Macro, "\\operatorname{conv}"],  // convex hull
        dist: [Macro, "\\operatorname{dist}"],  // distance metric
        dom: [Macro, "\\operatorname{dom}"],  // domain
        id: [Macro, "\\operatorname{id}"],  // identity function
        range: [Macro, "\\operatorname{range}"],  // range (synonym for image)
        supp: [Macro, "\\operatorname{supp}"],  // support
        vol: [Macro, "\\operatorname{vol}"],  // volume

        // --- spaces ---
        Alt: [Macro, "\\operatorname{Alt}"],  // alternating group
        Aut: [Macro, "\\operatorname{Aut}"],  // automorphism group
        End: [Macro, "\\operatorname{End}"],  // endomorphism space
        Fun: [Macro, "\\operatorname{Fun}"],  // space of functions
        GL: [Macro, "\\operatorname{GL}"],  // general linear group
        Gal: [Macro, "\\operatorname{Gal}"],  // Galois group
        Hom: [Macro, "\\operatorname{Hom}"],  // homomorphisms
        Lin: [Macro, "\\operatorname{Lin}"],  // space of linear functions
        Lip: [Macro, "\\operatorname{Lip}"],  // space of Lipschitz functions
        Mat: [Macro, "\\operatorname{Mat}"],  // space of matrices
        Orth: [Macro, "\\operatorname{O}"],  // orthogonal group
        SL: [Macro, "\\operatorname{SL}"],  // special linear group
        SO: [Macro, "\\operatorname{SO}"],  // special orthogonal group
        SU: [Macro, "\\operatorname{SU}"],  // special unitary group
        Seq: [Macro, "\\operatorname{Seq}"],  // sequence space
        Skew: [Macro, "\\operatorname{Skew}"],  // space of skew-symmetric matrices
        Sym: [Macro, "\\operatorname{Sym}"],  // space of symmetric matrices
        Unit: [Macro, "\\operatorname{U}"],  // unitary group

        // --- category theory ---
        Mor: [Macro, "\\operatorname{Mor}"],  // morphisms
        Nat: [Macro, "\\operatorname{Nat}"],  // natural transformations
        Ob: [Macro, "\\operatorname{Ob}"],  // objects
        cat: [Macro, "\\mathord{\\mathbfsf{#1}}", 1],  // named category, e.g. \\cat{Set}
        coim: [Macro, "\\operatorname{coim}"],  // coimage
        coker: [Macro, "\\operatorname{coker}"],  // cokernel
        colim: [Macro, "\\operatorname*{colim}"],  // colimit
        op: [Macro, "{\\mathsf{op}}"],  // opposite category, e.g. C^\\op

        // --- optimization ---
        argmax: [Macro, "\\operatorname*{arg\\,max}"],
        argmin: [Macro, "\\operatorname*{arg\\,min}"],
        clip: [Macro, "\\operatorname{clip}"],  // clipping operator
        essinf: [Macro, "\\operatorname*{ess\\,inf}"],  // essential infimum
        esssup: [Macro, "\\operatorname*{ess\\,sup}"],  // essential supremum
        hard: [Macro, "\\operatorname{hard}"],  // hard thresholding operator
        maximize: [Macro, "\\operatorname*{maximize}"],
        minimize: [Macro, "\\operatorname*{minimize}"],
        prox: [Macro, "\\operatorname{prox}"],  // proximal operator
        soft: [Macro, "\\operatorname{soft}"],  // soft thresholding operator

        // --- trigonometry ---
        // NOTE: MathJax already defines \\sin, \\cos, \\tan, \\csc, \\sec, \\cot,
        //  \\sinh, \\cosh, \\tanh, \\coth, \\arcsin, \\arccos, and \\arctan.
        acos: [Macro, "\\operatorname{acos}"],
        acosh: [Macro, "\\operatorname{acosh}"],
        asin: [Macro, "\\operatorname{asin}"],
        asinh: [Macro, "\\operatorname{asinh}"],
        atan: [Macro, "\\operatorname{atan}"],
        atanh: [Macro, "\\operatorname{atanh}"],
        atantwo: [Macro, "\\operatorname{atan2}"],  // two-argument inverse tangent

        // --- special functions ---
        Im: [Macro, "\\operatorname{Im}"],  // imaginary part
        Re: [Macro, "\\operatorname{Re}"],  // real part
        erf: [Macro, "\\operatorname{erf}"],  // error function
        erfc: [Macro, "\\operatorname{erfc}"],  // complementary error function
        erfcx: [Macro, "\\operatorname{erfcx}"],  // scaled complementary error function
        erfi: [Macro, "\\operatorname{erfi}"],  // imaginary error function
        lcm: [Macro, "\\operatorname{lcm}"],  // least common multiple (\\gcd is already defined by MathJax)
        rect: [Macro, "\\operatorname{rect}"],  // rect function (also known as boxcar)
        round: [Macro, "\\operatorname{round}"],  // rounding to nearest integer
        sign: [Macro, "\\operatorname{sign}"],  // signum
        sinc: [Macro, "\\operatorname{sinc}"],  // sinus cardinalis function sin(πx)/πx
        trunc: [Macro, "\\operatorname{trunc}"],  // truncation towards zero

        // --- probability theory ---
        Corr: [Macro, "\\operatorname{Corr}"],  // correlation
        Cov: [Macro, "\\operatorname{Cov}"],  // covariance
        E: [Macro, "\\operatorname{\\mathbf{E}}"],  // expected value
        Var: [Macro, "\\operatorname{Var}"],  // variance

        IQR: [Macro, "\\operatorname{IQR}"],  // interquartile range
        JS: [Macro, "\\operatorname{D_{\\scriptscriptstyle\\mathsf{JS}}}"],  // Jensen–Shannon divergence
        KL: [Macro, "\\operatorname{D_{\\scriptscriptstyle\\mathsf{KL}}}"],  // kullback-leibler divergence
        Law: [Macro, "\\operatorname{Law}"],  // distribution of a random variable
        // Pr: [Macro, "\\operatorname*{Pr}"],  // probability (already defined by MathJax)
        TV: [Macro, "\\operatorname{d_{\\scriptscriptstyle\\mathsf{TV}}}"],  // total variation distance
        avg: [Macro, "\\operatorname{avg}"],  // arithmetic sample mean
        bias: [Macro, "\\operatorname{bias}"],  // bias of an estimator
        given: [Macro, "\\mid"],  // conditional probability
        iid: [Macro, "\\mathord{\\mathsf{iid}}"],  // independent and identically distributed
        iidsim: [Macro, "\\mathrel{\\overset{\\mathclap{\\scriptscriptstyle\\mathsf{iid}}}{\\sim}}"],  // independent and identically distributed
        indep: [Macro, "\\mathrel{\\perp\\!\\!\\!\\perp}"],  // independence
        median: [Macro, "\\operatorname{median}"],  // median (sample or distribution)
        sample: [Macro, "\\operatorname{sample}"],  // draw a sample, e.g. x ← sample(p)
        std: [Macro, "\\operatorname{std}"],  // sample standard deviation
        // distributions
        Ber: [Macro, "\\operatorname{Ber}"],  // Bernoulli distribution
        BetaDist: [Macro, "\\operatorname{Beta}"],  // beta distribution
        Bin: [Macro, "\\operatorname{Bin}"],  // binomial distribution
        Cat: [Macro, "\\operatorname{Cat}"],  // categorical distribution
        Cauchy: [Macro, "\\operatorname{Cauchy}"],  // Cauchy distribution
        Dir: [Macro, "\\operatorname{Dir}"],  // Dirichlet distribution
        Exp: [Macro, "\\operatorname{Exp}"],  // exponential distribution
        Gam: [Macro, "\\operatorname{Gamma}"],  // gamma distribution
        Geom: [Macro, "\\operatorname{Geom}"],  // geometric distribution
        Lap: [Macro, "\\operatorname{Lap}"],  // Laplace distribution
        LogNormal: [Macro, "\\operatorname{LogNormal}"],  // log-normal distribution
        Mult: [Macro, "\\operatorname{Mult}"],  // multinomial distribution
        Normal: [Macro, "\\operatorname{Normal}"],  // normal distribution
        Pois: [Macro, "\\operatorname{Pois}"],  // Poisson distribution
        Unif: [Macro, "\\operatorname{Unif}"],  // uniform distribution
        Weibull: [Macro, "\\operatorname{Weibull}"],  // Weibull distribution
        Wishart: [Macro, "\\operatorname{Wishart}"],  // Wishart distribution

        // --- machine learning ---
        // activation functions
        elu: [Macro, "\\operatorname{ELU}"],  // exponential linear unit
        gelu: [Macro, "\\operatorname{GELU}"],  // Gaussian error linear unit
        hardshrink: [Macro, "\\operatorname{hardshrink}"],  // ⟦|x|>λ ? x : 0⟧
        hardtanh: [Macro, "\\operatorname{hardtanh}"],  // clip(x, -1, 1)
        leakyrelu: [Macro, "\\operatorname{LeakyReLU}"],  // leaky rectified linear unit
        logit: [Macro, "\\operatorname{logit}"],  // log(x/(1-x))
        logsoftmax: [Macro, "\\operatorname{logsoftmax}"],  // x - logsumexp(x)
        logsumexp: [Macro, "\\operatorname{logsumexp}"],  // log ∑ᵢexp(xᵢ)
        mish: [Macro, "\\operatorname{Mish}"],  // x⋅tanh(softplus(x))
        probit: [Macro, "\\operatorname{probit}"],  // Φ⁻¹(x), inverse of the standard normal CDF
        relu: [Macro, "\\operatorname{ReLU}"],  // rectified linear unit
        selu: [Macro, "\\operatorname{SELU}"],  // scaled exponential linear unit
        sigmoid: [Macro, "\\operatorname{sigmoid}"],  // 1/(1+exp(-x))
        silu: [Macro, "\\operatorname{SiLU}"],  // sigmoid linear unit, also known as Swish
        softmax: [Macro, "\\operatorname{softmax}"],  // exp(xᵢ)/∑ⱼexp(xⱼ)
        softplus: [Macro, "\\operatorname{softplus}"],  // log(1+exp(x))
        softshrink: [Macro, "\\operatorname{softshrink}"],  // sign(x)⋅max(|x|-λ, 0)
        softsign: [Macro, "\\operatorname{softsign}"],  // x/(1+|x|)
        // model types
        CNN: [Macro, "\\operatorname{CNN}"],  // convolutional neural network
        FFN: [Macro, "\\operatorname{FFN}"],  // feed forward network
        GAN: [Macro, "\\operatorname{GAN}"],  // generative adversarial network
        GAT: [Macro, "\\operatorname{GAT}"],  // graph attention network
        GCN: [Macro, "\\operatorname{GCN}"],  // graph convolutional network
        GMM: [Macro, "\\operatorname{GMM}"],  // Gaussian mixture model
        GNN: [Macro, "\\operatorname{GNN}"],  // graph neural network
        GPR: [Macro, "\\operatorname{GPR}"],  // Gaussian process regression
        GRU: [Macro, "\\operatorname{GRU}"],  // gated recurrent unit
        HMM: [Macro, "\\operatorname{HMM}"],  // hidden Markov model
        LLM: [Macro, "\\operatorname{LLM}"],  // large language model
        LSTM: [Macro, "\\operatorname{LSTM}"],  // long short-term memory
        MLP: [Macro, "\\operatorname{MLP}"],  // multilayer perceptron
        MoE: [Macro, "\\operatorname{MoE}"],  // mixture of experts
        NN: [Macro, "\\operatorname{NN}"],  // neural network
        RNN: [Macro, "\\operatorname{RNN}"],  // recurrent neural network
        SSM: [Macro, "\\operatorname{SSM}"],  // state-space model
        SVM: [Macro, "\\operatorname{SVM}"],  // support vector machine
        VAE: [Macro, "\\operatorname{VAE}"],  // variational autoencoder
        ViT: [Macro, "\\operatorname{ViT}"],  // vision transformer
        // cells
        GRUCell: [Macro, "\\operatorname{GRUCell}"],  // gated recurrent unit cell
        LSTMCell: [Macro, "\\operatorname{LSTMCell}"],  // long short-term memory cell
        RNNCell: [Macro, "\\operatorname{RNNCell}"],  // recurrent neural network cell
        // layers
        Attention: [Macro, "\\operatorname{Attention}"],  // attention mechanism
        Attn: [Macro, "\\operatorname{Attn}"],  // attention mechanism (short form)
        BatchNorm: [Macro, "\\operatorname{BatchNorm}"],  // batch normalization
        Dropout: [Macro, "\\operatorname{Dropout}"],  // dropout
        LayerNorm: [Macro, "\\operatorname{LayerNorm}"],  // layer normalization
        // loss functions
        AUC: [Macro, "\\operatorname{AUC}"],  // area under curve
        BCE: [Macro, "\\operatorname{BCE}"],  // binary crossentropy
        BRIER: [Macro, "\\operatorname{BS}"],  // Brier score
        CRPS: [Macro, "\\operatorname{CRPS}"],  // continuous ranked probability score
        ELBO: [Macro, "\\operatorname{ELBO}"],  // evidence lower bound
        MAD: [Macro, "\\operatorname{MAD}"],  // median absolute deviation
        MAE: [Macro, "\\operatorname{MAE}"],  // mean absolute error
        MAPE: [Macro, "\\operatorname{MAPE}"],  // mean absolute percentage error
        MASE: [Macro, "\\operatorname{MASE}"],  // mean absolute scaled error
        MSE: [Macro, "\\operatorname{MSE}"],  // mean squared error
        ND: [Macro, "\\operatorname{ND}"],  // normalized deviation
        NLL: [Macro, "\\operatorname{NLL}"],  // negative log-likelihood
        NRMSE: [Macro, "\\operatorname{NRMSE}"],  // normalized root mean squared error
        QL: [Macro, "\\operatorname{QL}"],  // quantile loss
        RMAE: [Macro, "\\operatorname{RMAE}"],  // relative mean absolute error
        RMSE: [Macro, "\\operatorname{RMSE}"],  // root mean squared error

        // --- calculus ---
        D: [Macro, "\\mathord{\\mathbf{D}}"],  // total derivative
        F: [Macro, "\\mathord{\\mathcal{F}}"],  // Fourier transform
        Hess: [Macro, "\\mathord{\\mathbf{H}}"],  // Hessian
        Jac: [Macro, "\\mathord{\\mathbf{J}}"],  // Jacobian
        curl: [Macro, "\\operatorname{curl}"],
        dd: [Macro, "\\mathop{}\\!\\mathrm{d}"],  // differential
        divg: [Macro, "\\operatorname{div}"],  // divergence
        dv: [parseDerivative, "\\dd"],  // derivative
        fdv: [parseDerivative, "\\delta"],  // functional derivative
        grad: [Macro, "\\operatorname{grad}"],  // gradient
        hvp: [Macro, "\\operatorname{hvp}"],  // Hessian-vector product
        jvp: [Macro, "\\operatorname{jvp}"],  // Jacobian-vector product
        pdv: [parseDerivative, "\\partial"],  // partial derivative
        vjp: [Macro, "\\operatorname{vjp}"],  // vector-Jacobian product

        // --- matrices ---
        // NOTE: The optional argument sets the column alignment, e.g. \\bmat[r]{…}.
        amat: [Macro, "\\left\\langle\\begin{matrix*}[#1] #2 \\end{matrix*}\\right\\rangle", 2, "c"],  // ⟨A⟩ (angle)
        bmat: [Macro, "\\begin{bmatrix*}[#1] #2 \\end{bmatrix*}", 2, "c"],  // [A] (bracket)
        cmat: [Macro, "\\begin{Bmatrix*}[#1] #2 \\end{Bmatrix*}", 2, "c"],  // {A} (curly)
        mat: [Macro, "\\begin{matrix*}[#1] #2 \\end{matrix*}", 2, "c"],  // A (blank)
        nmat: [Macro, "\\begin{Vmatrix*}[#1] #2 \\end{Vmatrix*}", 2, "c"],  // ‖A‖ (norm)
        pmat: [Macro, "\\begin{pmatrix*}[#1] #2 \\end{pmatrix*}", 2, "c"],  // (A) (parentheses)
        vmat: [Macro, "\\begin{vmatrix*}[#1] #2 \\end{vmatrix*}", 2, "c"],  // |A| (vertical)
        // small variants for inline math
        asmat: [Macro, "\\left\\langle\\begin{smallmatrix*}[#1] #2 \\end{smallmatrix*}\\right\\rangle", 2, "c"],  // ⟨A⟩ (angle)
        bsmat: [Macro, "\\begin{bsmallmatrix*}[#1] #2 \\end{bsmallmatrix*}", 2, "c"],  // [A] (bracket)
        csmat: [Macro, "\\begin{Bsmallmatrix*}[#1] #2 \\end{Bsmallmatrix*}", 2, "c"],  // {A} (curly)
        nsmat: [Macro, "\\begin{Vsmallmatrix*}[#1] #2 \\end{Vsmallmatrix*}", 2, "c"],  // ‖A‖ (norm)
        psmat: [Macro, "\\begin{psmallmatrix*}[#1] #2 \\end{psmallmatrix*}", 2, "c"],  // (A) (parentheses)
        smat: [Macro, "\\begin{smallmatrix*}[#1] #2 \\end{smallmatrix*}", 2, "c"],  // A (blank)
        vsmat: [Macro, "\\begin{vsmallmatrix*}[#1] #2 \\end{vsmallmatrix*}", 2, "c"],  // |A| (vertical)

        // NOTE: The beamer-aware macros (\\underbrace<overlay>{…}, …) of the LaTeX package are not included.
    });

    // Let \\left and \\right accept these characters, which MathJax does not support by default.
    new DelimiterMap("mathoperators-delimiters", ParseMethods.delimiter, {"⟦": "⟦", "⟧": "⟧"});

    // Mark the extension as compatible; otherwise the loader warns about a missing version.
    MathJax.loader.checkVersion("[mathoperators]/mathoperators.js", MathJax.version, "tex-extension");
    Configuration.create("mathoperators", {
        handler: {macro: ["mathoperators"], delimiter: ["mathoperators-delimiters"]},
    });
})();

# Keep the original command working without adding MAT to the core package.
include("examples/setup.jl")
include("examples/yahoo.jl")

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end

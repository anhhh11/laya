use clap::Parser;
use laya_server::{
    Cli, Commands, run_benchmark, run_doctor, run_export, run_export_skill, run_mcp, run_predict,
    run_serve,
};

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let res = match cli.command {
        Commands::Doctor(ref args) => run_doctor(args).map(|_| ()),
        Commands::Benchmark(ref args) => run_benchmark(args).map(|_| ()),
        Commands::Predict(ref args) => run_predict(args).await.map(|_| ()),
        Commands::Serve(args) => run_serve(args).await,
        Commands::Export(ref args) => run_export(args).map(|_| ()),
        Commands::Mcp(args) => run_mcp(args).await,
        Commands::ExportSkill(ref args) => run_export_skill(args).map(|_| ()),
    };
    if let Err(err) = res {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

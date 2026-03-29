use std::path::PathBuf;

use clap::{Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(name = "rknpu_gen")]
#[command(about = "Explicit matmul pragma generator for RK3588 NPU", long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    Generate {
        input: PathBuf,
        #[arg(long = "out-dir")]
        out_dir: PathBuf,
    },
    Rewrite {
        input: PathBuf,
        #[arg(long = "out-dir")]
        out_dir: PathBuf,
    },
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Generate { input, out_dir } => {
            let artifact = rknpu_gen::generate(&input, &out_dir)?;
            println!("IR: {}", artifact.ir_path.display());
            println!("C: {}", artifact.c_path.display());
        }
        Commands::Rewrite { input, out_dir } => {
            let artifact = rknpu_gen::rewrite(&input, &out_dir)?;
            println!("IR: {}", artifact.ir_path.display());
            println!("C: {}", artifact.c_path.display());
            if let Some(path) = artifact.rewritten_path {
                println!("Rewritten: {}", path.display());
            }
        }
    }
    Ok(())
}

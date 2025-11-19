"""
Evaluation Module for RAG System
Tests the system with different chunk sizes (small, medium, large)
Implements comprehensive evaluation metrics:
- Retrieval Metrics: Hit Rate, MRR, Precision@K
- Answer Quality: Relevance, Faithfulness, ROUGE-L
- Semantic Metrics: Cosine Similarity, BLEU
"""

import os
import json
import logging
import torch
import numpy as np
from typing import List, Dict, Any, Tuple
from pathlib import Path
from collections import Counter

# Evaluation libraries
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# Download NLTK data if needed
import nltk
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


class RAGEvaluator:
    """Evaluator for RAG system with multiple chunk sizes."""
    
    # Chunk size configurations as per assignment requirements
    CHUNK_CONFIGS = {
        'small': {'chunk_size': 250, 'chunk_overlap': 50},      # 200-300 characters
        'medium': {'chunk_size': 550, 'chunk_overlap': 110},    # 500-600 characters
        'large': {'chunk_size': 900, 'chunk_overlap': 180}      # 800-1000 characters
    }
    
    def __init__(self, rag_system_class):
        """
        Initialize evaluator with comprehensive metrics.
        
        Args:
            rag_system_class: The SimpleRAG class (not instance)
        """
        self.rag_system_class = rag_system_class
        self.results = {}
        self.device = self._detect_device()
        
        # Initialize embedding model for semantic similarity
        logger.info("Loading embedding model for semantic metrics...")
        self.embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        self.embedding_model.to(self.device)
        
        # Initialize ROUGE scorer
        self.rouge_scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
        
        # BLEU smoothing function
        self.bleu_smoother = SmoothingFunction()
        
    def _detect_device(self) -> str:
        """Detect if GPU is available."""
        if torch.cuda.is_available():
            logger.info(f"GPU detected: {torch.cuda.get_device_name(0)}")
            logger.info(f"CUDA version: {torch.version.cuda}")
            return 'cuda'
        else:
            logger.info("No GPU detected, using CPU")
            return 'cpu'
    
    def load_test_data(self, test_file: str) -> List[Dict]:
        """Load test questions from JSON file."""
        with open(test_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data.get("test_questions", [])
    
    def calculate_retrieval_metrics(self, retrieved_docs: List[str], ground_truth_docs: List[str], k: int = 5) -> Dict[str, float]:
        """
        Calculate retrieval metrics: Hit Rate, MRR, Precision@K.
        
        Args:
            retrieved_docs: List of retrieved document IDs/names
            ground_truth_docs: List of ground truth document IDs/names
            k: Top-K for Precision@K
            
        Returns:
            Dictionary with retrieval metrics
        """
        metrics = {}
        
        # Hit Rate: Did we retrieve at least one relevant document?
        hit = any(doc in ground_truth_docs for doc in retrieved_docs)
        metrics['hit_rate'] = 1.0 if hit else 0.0
        
        # Mean Reciprocal Rank: Position of first relevant document
        mrr = 0.0
        for i, doc in enumerate(retrieved_docs, 1):
            if doc in ground_truth_docs:
                mrr = 1.0 / i
                break
        metrics['mrr'] = mrr
        
        # Precision@K: Proportion of relevant docs in top-K
        top_k_docs = retrieved_docs[:k]
        relevant_in_top_k = sum(1 for doc in top_k_docs if doc in ground_truth_docs)
        metrics[f'precision_at_{k}'] = relevant_in_top_k / k if k > 0 else 0.0
        
        return metrics
    
    def calculate_answer_quality_metrics(self, system_answer: str, ground_truth: str, 
                                         retrieved_context: str) -> Dict[str, float]:
        """
        Calculate answer quality metrics: Answer Relevance, Faithfulness, ROUGE-L.
        
        Args:
            system_answer: Generated answer
            ground_truth: Expected answer
            retrieved_context: Context used to generate answer
            
        Returns:
            Dictionary with answer quality metrics
        """
        metrics = {}
        
        # ROUGE-L Score: Longest common subsequence
        rouge_scores = self.rouge_scorer.score(ground_truth, system_answer)
        metrics['rouge_l_precision'] = rouge_scores['rougeL'].precision
        metrics['rouge_l_recall'] = rouge_scores['rougeL'].recall
        metrics['rouge_l_f1'] = rouge_scores['rougeL'].fmeasure
        
        # Answer Relevance: How well does answer relate to question (using keywords)
        # Simplified: Check if answer contains key concepts from ground truth
        ground_words = set(ground_truth.lower().split())
        answer_words = set(system_answer.lower().split())
        stop_words = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'in', 'on', 'at', 
                     'to', 'for', 'of', 'and', 'or', 'but', 'with', 'by', 'from'}
        ground_words = ground_words - stop_words
        answer_words = answer_words - stop_words
        
        if ground_words:
            overlap = len(ground_words.intersection(answer_words))
            metrics['answer_relevance'] = overlap / len(ground_words)
        else:
            metrics['answer_relevance'] = 0.0
        
        # Faithfulness: Is answer grounded in retrieved context?
        # Check what percentage of answer content appears in context
        answer_sentences = system_answer.lower().split('.')
        faithful_sentences = 0
        for sentence in answer_sentences:
            sentence = sentence.strip()
            if sentence and len(sentence) > 10:  # Skip very short sentences
                # Check if major words from sentence appear in context
                sentence_words = set(sentence.split()) - stop_words
                context_words = set(retrieved_context.lower().split())
                if sentence_words:
                    overlap_ratio = len(sentence_words.intersection(context_words)) / len(sentence_words)
                    if overlap_ratio > 0.5:  # At least 50% of words found in context
                        faithful_sentences += 1
        
        total_sentences = len([s for s in answer_sentences if s.strip() and len(s.strip()) > 10])
        metrics['faithfulness'] = faithful_sentences / total_sentences if total_sentences > 0 else 0.0
        
        return metrics
    
    def calculate_semantic_metrics(self, system_answer: str, ground_truth: str) -> Dict[str, float]:
        """
        Calculate semantic metrics: Cosine Similarity, BLEU Score.
        
        Args:
            system_answer: Generated answer
            ground_truth: Expected answer
            
        Returns:
            Dictionary with semantic metrics
        """
        metrics = {}
        
        # Cosine Similarity using sentence embeddings
        answer_embedding = self.embedding_model.encode([system_answer])
        ground_truth_embedding = self.embedding_model.encode([ground_truth])
        cos_sim = cosine_similarity(answer_embedding, ground_truth_embedding)[0][0]
        metrics['cosine_similarity'] = float(cos_sim)
        
        # BLEU Score: N-gram precision
        # Tokenize sentences
        reference = [ground_truth.lower().split()]
        candidate = system_answer.lower().split()
        
        # Calculate BLEU with smoothing (handles cases with no matching n-grams)
        bleu_score = sentence_bleu(reference, candidate, 
                                   smoothing_function=self.bleu_smoother.method1)
        metrics['bleu_score'] = bleu_score
        
        return metrics
    
    def calculate_comprehensive_metrics(self, system_answer: str, ground_truth: str, 
                                       is_answerable: bool, retrieved_docs: List[str] = None,
                                       ground_truth_docs: List[str] = None,
                                       retrieved_context: str = "") -> Dict[str, Any]:
        """
        Calculate all comprehensive evaluation metrics.
        
        Args:
            system_answer: System's generated answer
            ground_truth: Expected answer
            is_answerable: Whether question should be answerable
            retrieved_docs: List of retrieved document names
            ground_truth_docs: List of expected document names
            retrieved_context: Context used for generation
            
        Returns:
            Dictionary with all metrics
        """
        metrics = {}
        
        if is_answerable:
            # Retrieval Metrics
            if retrieved_docs and ground_truth_docs:
                retrieval_metrics = self.calculate_retrieval_metrics(retrieved_docs, ground_truth_docs)
                metrics.update(retrieval_metrics)
            
            # Answer Quality Metrics
            quality_metrics = self.calculate_answer_quality_metrics(system_answer, ground_truth, retrieved_context)
            metrics.update(quality_metrics)
            
            # Semantic Metrics
            semantic_metrics = self.calculate_semantic_metrics(system_answer, ground_truth)
            metrics.update(semantic_metrics)
            
            # Overall correctness based on multiple metrics
            # Consider answer correct if it scores well on multiple dimensions
            correctness_score = (
                metrics.get('rouge_l_f1', 0) * 0.3 +
                metrics.get('answer_relevance', 0) * 0.2 +
                metrics.get('cosine_similarity', 0) * 0.3 +
                metrics.get('faithfulness', 0) * 0.2
            )
            metrics['correctness_score'] = correctness_score
            metrics['is_correct'] = correctness_score > 0.4  # Threshold for correctness
            
        else:
            # For unanswerable questions, check if system admits not knowing
            dont_know_phrases = [
                "don't know", "don't have", "not available", "cannot answer",
                "no information", "not enough information", "cannot find",
                "not mentioned", "not provided"
            ]
            admits_unknown = any(phrase in system_answer.lower() for phrase in dont_know_phrases)
            metrics['admits_unknown'] = admits_unknown
            metrics['is_correct'] = admits_unknown
            metrics['correctness_score'] = 1.0 if admits_unknown else 0.0
        
        return metrics
    
    def evaluate_with_config(self, config_name: str, config: Dict, test_data: List[Dict], documents_path: str) -> Dict:
        """
        Evaluate RAG system with specific chunk configuration.
        
        Args:
            config_name: Name of configuration (small/medium/large)
            config: Chunk size configuration
            test_data: List of test questions
            documents_path: Path to documents
            
        Returns:
            Evaluation results
        """
        logger.info(f"\n{'='*80}")
        logger.info(f"Evaluating with {config_name.upper()} chunks: {config}")
        logger.info(f"{'='*80}")
        
        # Create RAG system with this configuration
        rag = self.rag_system_class()
        rag.chunk_size = config['chunk_size']
        rag.chunk_overlap = config['chunk_overlap']
        
        # Use separate persist directory for each config
        rag.persist_directory = f"./chroma_db_{config_name}"
        
        # Ingest documents
        logger.info("Ingesting documents...")
        rag.ingest_documents(documents_path)
        
        # Setup QA chain
        rag.load_vectorstore()
        rag.setup_qa_chain()
        
        # Evaluate each question
        results = []
        correct_count = 0
        answerable_correct = 0
        answerable_total = 0
        unanswerable_correct = 0
        unanswerable_total = 0
        
        # Log GPU status at start of evaluation
        if self.device == 'cuda':
            logger.info(f"Starting evaluation on GPU - Memory allocated: {torch.cuda.memory_allocated()/1024**2:.2f} MB")
        
        for item in test_data:
            question_id = item['id']
            question = item['question']
            ground_truth = item['ground_truth']
            is_answerable = item.get('answerable', True)
            ground_truth_docs = item.get('source_documents', [])
            
            logger.info(f"Question {question_id}/{len(test_data)}: {question[:60]}...")
            
            # Get answer with source documents
            try:
                result = rag.ask(question)
                system_answer = result['answer']
                source_docs = result.get('source_documents', [])
                
                # Extract document names and context
                retrieved_docs = []
                retrieved_context = ""
                for doc in source_docs:
                    # Extract filename from metadata
                    if hasattr(doc, 'metadata') and 'source' in doc.metadata:
                        doc_name = Path(doc.metadata['source']).name
                        retrieved_docs.append(doc_name)
                    # Get document content
                    if hasattr(doc, 'page_content'):
                        retrieved_context += doc.page_content + " "
                
            except Exception as e:
                logger.error(f"Error: {e}")
                system_answer = "Error generating answer"
                retrieved_docs = []
                retrieved_context = ""
            
            # Calculate comprehensive metrics
            metrics = self.calculate_comprehensive_metrics(
                system_answer, ground_truth, is_answerable,
                retrieved_docs, ground_truth_docs, retrieved_context
            )
            
            # Track statistics
            if metrics['is_correct']:
                correct_count += 1
            
            if is_answerable:
                answerable_total += 1
                if metrics['is_correct']:
                    answerable_correct += 1
            else:
                unanswerable_total += 1
                if metrics['is_correct']:
                    unanswerable_correct += 1
            
            results.append({
                'id': question_id,
                'question': question,
                'ground_truth': ground_truth,
                'system_answer': system_answer,
                'is_answerable': is_answerable,
                'is_correct': metrics['is_correct'],
                'retrieved_documents': retrieved_docs if is_answerable else [],
                'ground_truth_documents': ground_truth_docs if is_answerable else [],
                'metrics': metrics
            })
            
            # Log result with key metrics
            if is_answerable:
                logger.info(f"  Result: {'✓ CORRECT' if metrics['is_correct'] else '✗ INCORRECT'} "
                          f"| ROUGE-L: {metrics.get('rouge_l_f1', 0):.3f} "
                          f"| Cosine: {metrics.get('cosine_similarity', 0):.3f} "
                          f"| BLEU: {metrics.get('bleu_score', 0):.3f}")
            else:
                logger.info(f"  Result: {'✓ CORRECT' if metrics['is_correct'] else '✗ INCORRECT'}")
        
        # Calculate summary statistics
        overall_accuracy = (correct_count / len(test_data) * 100) if test_data else 0
        answerable_accuracy = (answerable_correct / answerable_total * 100) if answerable_total > 0 else 0
        unanswerable_accuracy = (unanswerable_correct / unanswerable_total * 100) if unanswerable_total > 0 else 0
        
        # Calculate average metrics for answerable questions
        avg_metrics = {}
        answerable_results = [r for r in results if r['is_answerable']]
        if answerable_results:
            metric_keys = ['hit_rate', 'mrr', 'precision_at_5', 'rouge_l_f1', 
                          'answer_relevance', 'faithfulness', 'cosine_similarity', 'bleu_score']
            for key in metric_keys:
                values = [r['metrics'].get(key, 0) for r in answerable_results]
                avg_metrics[f'avg_{key}'] = sum(values) / len(values) if values else 0.0
        
        summary = {
            'config_name': config_name,
            'chunk_size': config['chunk_size'],
            'chunk_overlap': config['chunk_overlap'],
            'total_questions': len(test_data),
            'correct_answers': correct_count,
            'overall_accuracy': overall_accuracy,
            'answerable_questions': answerable_total,
            'answerable_correct': answerable_correct,
            'answerable_accuracy': answerable_accuracy,
            'unanswerable_questions': unanswerable_total,
            'unanswerable_correct': unanswerable_correct,
            'unanswerable_accuracy': unanswerable_accuracy,
            'average_metrics': avg_metrics,
            'results': results
        }
        
        logger.info(f"\n{config_name.upper()} Chunks Results:")
        logger.info(f"  Overall Accuracy: {overall_accuracy:.2f}%")
        logger.info(f"  Answerable: {answerable_correct}/{answerable_total} ({answerable_accuracy:.2f}%)")
        logger.info(f"  Unanswerable: {unanswerable_correct}/{unanswerable_total} ({unanswerable_accuracy:.2f}%)")
        
        # Log average metrics
        if avg_metrics:
            logger.info(f"\n  Average Metrics:")
            logger.info(f"    Retrieval - Hit Rate: {avg_metrics.get('avg_hit_rate', 0):.3f}, "
                       f"MRR: {avg_metrics.get('avg_mrr', 0):.3f}, "
                       f"P@5: {avg_metrics.get('avg_precision_at_5', 0):.3f}")
            logger.info(f"    Quality - ROUGE-L: {avg_metrics.get('avg_rouge_l_f1', 0):.3f}, "
                       f"Relevance: {avg_metrics.get('avg_answer_relevance', 0):.3f}, "
                       f"Faithfulness: {avg_metrics.get('avg_faithfulness', 0):.3f}")
            logger.info(f"    Semantic - Cosine: {avg_metrics.get('avg_cosine_similarity', 0):.3f}, "
                       f"BLEU: {avg_metrics.get('avg_bleu_score', 0):.3f}")
        
        # Log GPU memory at end
        if self.device == 'cuda':
            logger.info(f"\n  GPU Memory: {torch.cuda.memory_allocated()/1024**2:.2f} MB")
        
        return summary
    
    def evaluate_all_configs(self, test_file: str, documents_path: str, output_file: str = "test_results.json"):
        """
        Run evaluation with all chunk configurations.
        
        Args:
            test_file: Path to test dataset JSON
            documents_path: Path to documents
            output_file: Path to save results
        """
        logger.info("\n" + "="*80)
        logger.info("STARTING COMPREHENSIVE EVALUATION")
        logger.info("Testing with SMALL, MEDIUM, and LARGE chunk sizes")
        logger.info("="*80 + "\n")
        
        # Load test data
        test_data = self.load_test_data(test_file)
        logger.info(f"Loaded {len(test_data)} test questions")
        
        # Run evaluation for each configuration
        all_results = {}
        
        for config_name, config in self.CHUNK_CONFIGS.items():
            try:
                result = self.evaluate_with_config(config_name, config, test_data, documents_path)
                all_results[config_name] = result
            except Exception as e:
                logger.error(f"Error evaluating {config_name} config: {e}")
                all_results[config_name] = {'error': str(e)}
        
        # Save results
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"\nResults saved to: {output_file}")
        
        # Print comparison summary
        self.print_comparison_summary(all_results)
        
        return all_results
    
    def print_comparison_summary(self, all_results: Dict):
        """Print comparison of all configurations with comprehensive metrics."""
        logger.info("\n" + "="*80)
        logger.info("EVALUATION SUMMARY - CHUNK SIZE COMPARISON")
        logger.info("="*80 + "\n")
        
        # Accuracy comparison
        print(f"{'Configuration':<15} {'Chunk Size':<12} {'Overlap':<10} {'Accuracy':<12} {'Answerable':<15} {'Unanswerable':<15}")
        print("-" * 90)
        
        for config_name in ['small', 'medium', 'large']:
            if config_name in all_results and 'error' not in all_results[config_name]:
                result = all_results[config_name]
                print(f"{config_name.upper():<15} "
                      f"{result['chunk_size']:<12} "
                      f"{result['chunk_overlap']:<10} "
                      f"{result['overall_accuracy']:>6.2f}%     "
                      f"{result['answerable_accuracy']:>6.2f}%         "
                      f"{result['unanswerable_accuracy']:>6.2f}%")
        
        # Comprehensive metrics comparison
        print("\n" + "="*90)
        print("COMPREHENSIVE METRICS COMPARISON")
        print("="*90)
        print(f"\n{'Metric':<25} {'SMALL':<20} {'MEDIUM':<20} {'LARGE':<20}")
        print("-" * 90)
        
        metric_names = [
            ('avg_hit_rate', 'Hit Rate'),
            ('avg_mrr', 'Mean Reciprocal Rank'),
            ('avg_precision_at_5', 'Precision@5'),
            ('avg_rouge_l_f1', 'ROUGE-L F1'),
            ('avg_answer_relevance', 'Answer Relevance'),
            ('avg_faithfulness', 'Faithfulness'),
            ('avg_cosine_similarity', 'Cosine Similarity'),
            ('avg_bleu_score', 'BLEU Score')
        ]
        
        for metric_key, metric_label in metric_names:
            values = []
            for config_name in ['small', 'medium', 'large']:
                if config_name in all_results and 'error' not in all_results[config_name]:
                    val = all_results[config_name].get('average_metrics', {}).get(metric_key, 0)
                    values.append(f"{val:.4f}")
                else:
                    values.append("N/A")
            print(f"{metric_label:<25} {values[0]:<20} {values[1]:<20} {values[2]:<20}")
        
        print("\n" + "="*90)
        
        # Find best configuration
        best_config = max(
            [(name, res) for name, res in all_results.items() if 'error' not in res],
            key=lambda x: x[1]['overall_accuracy'],
            default=(None, None)
        )
        
        if best_config[0]:
            print(f"\n🏆 BEST CONFIGURATION: {best_config[0].upper()}")
            print(f"   Overall Accuracy: {best_config[1]['overall_accuracy']:.2f}%")
            print(f"   Chunk Size: {best_config[1]['chunk_size']}")
            print(f"   Chunk Overlap: {best_config[1]['chunk_overlap']}")
            if 'average_metrics' in best_config[1]:
                am = best_config[1]['average_metrics']
                print(f"\n   Key Metrics:")
                print(f"   - Hit Rate: {am.get('avg_hit_rate', 0):.3f}")
                print(f"   - ROUGE-L F1: {am.get('avg_rouge_l_f1', 0):.3f}")
                print(f"   - Cosine Similarity: {am.get('avg_cosine_similarity', 0):.3f}")
                print(f"   - Faithfulness: {am.get('avg_faithfulness', 0):.3f}")


def main():
    """Run evaluation from command line."""
    import argparse
    from simple_rag import SimpleRAG
    
    parser = argparse.ArgumentParser(description="Evaluate RAG system with different chunk sizes")
    parser.add_argument('--test-file', type=str, default='test_dataset.json',
                       help='Path to test dataset JSON file')
    parser.add_argument('--documents', type=str, default='./corpus',
                       help='Path to documents directory (corpus folder)')
    parser.add_argument('--output', type=str, default='test_results.json',
                       help='Path to save evaluation results')
    
    args = parser.parse_args()
    
    # Run evaluation
    evaluator = RAGEvaluator(SimpleRAG)
    evaluator.evaluate_all_configs(args.test_file, args.documents, args.output)


if __name__ == "__main__":
    main()

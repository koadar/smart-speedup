"""
Tests for I/O and media operations.
"""

import pytest
import tempfile
import os
from unittest.mock import Mock, patch
from app.pipeline.io.media import (
    chain_atempo_filters,
    seconds_to_timestamp,
    get_file_hash,
    TempManager
)


class TestAtempo:
    
    def test_no_speed_change(self):
        factors = chain_atempo_filters(1.0)
        assert factors == []
    
    def test_speed_up_simple(self):
        factors = chain_atempo_filters(1.5)
        assert factors == [1.5]
    
    def test_speed_up_complex(self):
        factors = chain_atempo_filters(4.0)
        # Should break down 4.0 into 2.0 * 2.0
        assert factors == [2.0, 2.0]
    
    def test_speed_up_very_high(self):
        factors = chain_atempo_filters(8.0)
        # Should break down 8.0 into 2.0 * 2.0 * 2.0
        assert factors == [2.0, 2.0, 2.0]
    
    def test_slow_down_simple(self):
        factors = chain_atempo_filters(0.75)
        assert factors == [0.75]
    
    def test_slow_down_complex(self):
        factors = chain_atempo_filters(0.25)
        # Should break down 0.25 into 0.5 * 0.5
        assert factors == [0.5, 0.5]


class TestTimestamp:
    
    def test_seconds_to_timestamp(self):
        assert seconds_to_timestamp(0.0) == "0.000000"
        assert seconds_to_timestamp(1.5) == "1.500000"
        assert seconds_to_timestamp(123.456789) == "123.456789"


class TestFileHash:
    
    def test_file_hash_consistency(self):
        # Create temporary file with known content
        with tempfile.NamedTemporaryFile(mode='w', delete=False) as f:
            f.write("test content")
            temp_path = f.name
        
        try:
            hash1 = get_file_hash(temp_path)
            hash2 = get_file_hash(temp_path)
            
            # Same file should have same hash
            assert hash1 == hash2
            assert len(hash1) == 16  # Should be truncated to 16 chars
            
        finally:
            os.unlink(temp_path)
    
    def test_different_files_different_hashes(self):
        # Create two temporary files with different content
        with tempfile.NamedTemporaryFile(mode='w', delete=False) as f1:
            f1.write("content1")
            temp_path1 = f1.name
        
        with tempfile.NamedTemporaryFile(mode='w', delete=False) as f2:
            f2.write("content2")
            temp_path2 = f2.name
        
        try:
            hash1 = get_file_hash(temp_path1)
            hash2 = get_file_hash(temp_path2)
            
            # Different files should have different hashes
            assert hash1 != hash2
            
        finally:
            os.unlink(temp_path1)
            os.unlink(temp_path2)


class TestTempManager:
    
    def test_temp_manager_basic(self):
        with TempManager() as tm:
            # Get temporary path
            temp_path = tm.get_temp_path("test.txt")
            
            # Should be in temp directory
            assert tm.temp_dir in temp_path
            assert temp_path.endswith("test.txt")
            
            # Should be tracked in artifacts
            assert "test.txt" in tm.artifacts
            assert tm.artifacts["test.txt"] == temp_path
    
    def test_temp_manager_caching_disabled(self):
        with TempManager(enable_cache=False) as tm:
            assert tm.cache_dir is None
            assert not tm.enable_cache
            
            # Cache operations should do nothing
            assert tm.get_cache_path("key", ".ext") is None
            assert not tm.cache_exists("key", ".ext")
    
    def test_temp_manager_caching_enabled(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            with TempManager(cache_dir=cache_dir, enable_cache=True) as tm:
                assert tm.cache_dir == cache_dir
                assert tm.enable_cache
                
                # Cache path should be generated
                cache_path = tm.get_cache_path("test_key", ".json")
                expected_path = os.path.join(cache_dir, "test_key.json")
                assert cache_path == expected_path
    
    def test_temp_manager_cache_operations(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            with TempManager(cache_dir=cache_dir, enable_cache=True) as tm:
                # Create a test file
                test_content = "test data"
                temp_file = tm.get_temp_path("test.txt")
                with open(temp_file, 'w') as f:
                    f.write(test_content)
                
                # Copy to cache
                cache_key = "test_key"
                tm.copy_to_cache(temp_file, cache_key, ".txt")
                
                # Check cache exists
                assert tm.cache_exists(cache_key, ".txt")
                
                # Copy from cache to new location
                new_file = tm.get_temp_path("from_cache.txt")
                success = tm.copy_from_cache(cache_key, new_file, ".txt")
                assert success
                
                # Verify content
                with open(new_file, 'r') as f:
                    assert f.read() == test_content


if __name__ == "__main__":
    pytest.main([__file__])





"""Tests for user account creation, PBKDF2 hashing, and authentication."""
from pathlib import Path

from src.history import create_user, get_user_count, init_db, verify_user


def test_user_registration_and_verification(tmp_path: Path):
    test_db = tmp_path / "test_auth.db"
    init_db(test_db)

    # Initial count must be 0
    assert get_user_count(test_db) == 0

    # Create first account
    ok, msg = create_user(
        username="rahul",
        password="MySecurePassword@123",
        name="Rahul Poojary",
        role="admin",
        email="rahul@example.com",
        db_path=test_db,
    )
    assert ok is True
    assert get_user_count(test_db) == 1

    # Verify correct password succeeds
    user = verify_user("rahul", "MySecurePassword@123", db_path=test_db)
    assert user is not None
    assert user["username"] == "rahul"
    assert user["name"] == "Rahul Poojary"
    assert user["role"] == "admin"

    # Verify wrong password fails
    wrong_user = verify_user("rahul", "WrongPassword", db_path=test_db)
    assert wrong_user is None

    # Duplicate username registration fails
    dup_ok, dup_msg = create_user(
        username="rahul",
        password="AnotherPassword",
        name="Duplicate Rahul",
        role="mentor",
        db_path=test_db,
    )
    assert dup_ok is False
    assert "already taken" in dup_msg.lower()

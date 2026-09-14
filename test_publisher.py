import os
import unittest
from publisher import format_short_title, build_short_description, YouTubePublisher


class TestPublisher(unittest.TestCase):

    def test_format_short_title(self):
        # 1. Adds #Shorts if missing
        t = format_short_title("Insane 1v5 Clutch")
        self.assertEqual(t, "Insane 1v5 Clutch #Shorts")

        # 2. Leaves #Shorts alone if already present (case-insensitive)
        t_exist = format_short_title("Insane 1v5 Clutch #shorts")
        self.assertEqual(t_exist, "Insane 1v5 Clutch #shorts")

        # 3. Enforces 100 character max limit
        long_title = "A" * 95
        t_long = format_short_title(long_title)
        self.assertLessEqual(len(t_long), 100)
        self.assertTrue(t_long.endswith("#Shorts"))

    def test_build_short_description(self):
        desc = build_short_description(
            title="Speed Screaming At Roblox Monster",
            creator_name="IShowSpeed",
            source_url="https://youtube.com/watch?v=sample123",
        )
        self.assertIn("Speed Screaming At Roblox Monster", desc)
        self.assertIn("Credit to Creator: IShowSpeed", desc)
        self.assertIn("https://youtube.com/watch?v=sample123", desc)
        self.assertIn("#Shorts", desc)
        self.assertIn("#Gaming", desc)

    def test_missing_client_secrets_raises(self):
        with self.assertRaises(FileNotFoundError):
            YouTubePublisher(
                client_secrets_file="non_existent_secret.json",
                token_file="temp_token.pickle",
            )


if __name__ == "__main__":
    unittest.main()

# Incident note: image manifest drift
Date: 2026-06-19
Service: Cedar & Finch storefront

When dist assets and the CDN alias reader disagree about responsive image filenames, a full CDN purge does not repair the mismatch. The safe recovery is to keep the alias on the last matched bundle or rebuild with the naming mode expected by the active reader. Do not force a new alias when 404s name files from a different manifest.

Customer-facing drafts require release and customer-care approval. Technical notes must avoid shopper cookie samples, email addresses, invoice details, and payment references.

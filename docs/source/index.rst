.. CineRec documentation master file, created by
   sphinx-quickstart on Sun Apr 26 19:13:55 2026.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

Welcome to CineRec's Backend Documentation!
=============================================

CineRec is a next-generation movie recommendation system powered by advanced Machine Learning techniques. This documentation covers the complete API surface, database models, and ML pipelines that power the application.

Overview
--------

CineRec addresses the challenge of choice overload in streaming platforms by delivering hyper-personalized movie recommendations. The system uses a hybrid approach that combines user interaction patterns with semantic content analysis to provide accurate suggestions, even for new users with limited viewing history.

Key Features
------------

* **Hybrid Recommendation Engine:** Combines collaborative filtering with content-based filtering for accurate recommendations.
* **Cold-Start Solution:** Intelligent onboarding questionnaire captures user preferences.
* **Secure Authentication:** JWT-based stateless authentication with Argon2 password hashing.
* **FastAPI Backend:** High-performance RESTful APIs.

API Reference
-------------

.. toctree::
   :maxdepth: 2
   :caption: API Modules:

   modules

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`

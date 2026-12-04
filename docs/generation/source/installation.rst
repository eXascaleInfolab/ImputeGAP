############
Installation
############

.. _system-requirements:

System Requirements
~~~~~~~~~~~~~~~~~~~

ImputeGAP is compatible with Python>=3.11 and Unix/WSL environment.

.. _installation:

.. tabs::


    .. tab:: pip

        If you are using ImputeGAP for the first time, the following script installs the required dependencies through a virtual environment.

            .. code-block:: bash

                git clone https://github.com/eXascaleInfolab/ImputeGAP.git
                cd ImputeGAP/
                source imputegap_lib.sh  # install all C++, Python, and visualization dependencies


        Run the following command to install the latest version of ImputeGAP:

        .. code-block:: bash

            pip install imputegap



    .. tab:: source

            To install ImputeGAP directly from the GitHub source in editable mode, clone the repository and run the source script:

            .. code-block:: bash

                git clone https://github.com/eXascaleInfolab/ImputeGAP.git
                cd ImputeGAP/
                source imputegap_source.sh   # install all C++, Python, and visualization dependencies

                pip install -e . # local installation


    .. tab:: docker

        .. tabs::

            .. tab:: Linux/Windows

                Pull the ImputeGAP Docker image:

                .. code-block:: powershell

                     docker pull qnater/imputegap:1.1.3

                Run the Docker container:

                .. code-block:: powershell

                    docker run -p 127.0.0.1:8888:8888 qnater/imputegap:1.1.3

                Once the container is running, copy and paste the Jupyter Notebook URL containing the automatically generated authentication token from your terminal into your web browser:

                .. code-block:: powershell

                    http://127.0.0.1:8888



            .. tab:: MacOS


                Pull the ImputeGAP Docker image:

                .. code-block:: powershell

                    docker pull --platform linux/x86_64 qnater/imputegap:1.1.3

                Run the Docker container:

                .. code-block:: powershell

                    docker run -p 127.0.0.1:8888:8888 qnater/imputegap:1.1.3

                Once the container is running, copy and paste the Jupyter Notebook URL containing the automatically generated authentication token from your terminal into your web browser:

                .. code-block:: powershell

                   http://127.0.0.1:8888



Troubleshooting
~~~~~~~~~~~~~~~

If you face any problems, please open an issue here:

https://github.com/eXascaleInfolab/ImputeGAP/issues


